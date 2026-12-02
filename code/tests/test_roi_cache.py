"""``data.roi_cache``: box geometry, cache identity and shard I/O.

The cache is a ~91 GB FROZEN artifact, so two things in it are contracts:

* its **key** -- a wrong key silently reuses another build's pixels, which is the
  one failure mode that invalidates every downstream comparison while looking
  healthy (hence the fail-loudly gates);
* its **box rule** -- the stored crop must CONTAIN every kept clip's box, or the
  loader's sub-crop clips the ROI.

Both are pure functions of the landmark track and the frame size, so every test
here runs with no video decode and no cache on disk. The regression that
motivated the module: ``valid_rows`` used to exclude a frame only when ALL
target landmarks were ``(0,0)``, while ``missing_frame_mask`` (the dataset's
drop rule) fires when ANY is -- one partially-sentinel frame then stretched the
union box to the image corner.
"""
import json

import numpy as np
import pytest

from data import roi_cache as rc
from data import tir_resp_dataset as trd

LABELS = trd.TARGET_LANDMARKS                 # 1-indexed, the 12-pt default
IDX = trd.TARGET_LANDMARK_IDX                 # 0-indexed numpy indices
RAW = '/fake/raw'
SESSIONS = [{'session': 'S001_T1'}, {'session': 'S002_T1'}]
W, H, PAD = 726, 480, 0.2

#: A 4-FRAME clip window at 1 fps, so `_cloud()`'s default 6 frames span two
#: overlapping windows and the hull is exercised over real WINDOWS (the shipped
#: 8 s x 25 fps = 200-frame window would swallow any synthetic track).
CLIP_S, FPS = 4.0, 1.0


def _hull(pts, labels=LABELS, padding=PAD, crop_rule=trd.DEFAULT_CROP_RULE):
    """`hull_box` for the test geometry."""
    return rc.hull_box(pts, labels, padding, W, H, crop_rule=crop_rule,
                       clip_seconds=CLIP_S, fps=FPS)


def _cloud(n=6, seed=0):
    """A plausible nose+mouth cloud: all 28 landmarks in a face-sized box."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(300, 400, size=(n, trd.NUM_LANDMARKS)),
                     rng.uniform(180, 300, size=(n, trd.NUM_LANDMARKS))],
                    axis=-1).astype(np.float32)


# --------------------------------------------------------------------------- #
# label -> index conversion (the 1.8x box bug)
# --------------------------------------------------------------------------- #
def test_landmark_indices_are_one_indexed():
    assert rc.landmark_indices((10, 21)) == (9, 20)
    assert rc.landmark_indices(LABELS) == IDX


def test_landmark_indices_rejects_out_of_range():
    with pytest.raises(ValueError, match='outside 1..28'):
        rc.landmark_indices((29,))


def test_landmark_indices_rejects_an_empty_set():
    with pytest.raises(ValueError, match='empty landmark set'):
        rc.landmark_indices(())


def test_landmark_set_name_recognises_the_presets():
    assert rc.landmark_set_name(LABELS) == 'nose_mouth'
    assert rc.landmark_set_name((10, 21)) == 'nostrils'
    assert rc.landmark_set_name((11, 12, 13)) == 'custom'


# --------------------------------------------------------------------------- #
# corpus identity
# --------------------------------------------------------------------------- #
def test_corpus_digest_is_order_independent_and_counts_sessions():
    a = rc.corpus_digest([{'session': 'B_T1'}, {'session': 'A_T1'}])
    b = rc.corpus_digest([{'session': 'A_T1'}, {'session': 'B_T1'}])
    assert a == b
    assert a.endswith('n2')


def test_corpus_digest_changes_with_the_corpus():
    one = rc.corpus_digest([{'session': 'A_T1'}])
    two = rc.corpus_digest([{'session': 'A_T1'}, {'session': 'A_T2'}])
    assert one != two


# --------------------------------------------------------------------------- #
# valid_rows -- MUST mirror missing_frame_mask
# --------------------------------------------------------------------------- #
def test_valid_rows_drops_a_whole_row_sentinel():
    pts = _cloud()
    pts[3] = 0.0
    keep = rc.valid_rows(pts, LABELS)
    assert keep.shape == (5, len(LABELS), 2)
    assert not np.isclose(keep, 0.0).all(axis=(1, 2)).any()


def test_valid_rows_drops_a_row_with_any_non_finite_landmark():
    pts = _cloud()
    pts[2, IDX[3], :] = np.nan
    assert rc.valid_rows(pts, LABELS).shape[0] == 5


def test_valid_rows_drops_a_row_with_ANY_target_landmark_at_the_origin():
    """THE regression: one partially-sentinel frame must drop the whole row.

    ``missing_frame_mask`` fires on ``.any()``; the old copy here used
    ``.all()``, which kept the row and stretched the union box to the corner.
    """
    pts = _cloud()
    pts[4, IDX[5], :] = 0.0                   # ONE of twelve target points
    keep = rc.valid_rows(pts, LABELS)
    assert keep.shape[0] == 5, 'a single (0,0) target landmark must drop the row'


def test_valid_rows_keeps_a_partially_degenerate_frame_out_of_the_box():
    """One partially-sentinel frame must not drag the box to the corner.

    The PRE-FIX rule kept the frame, so its ``(0,0)`` point entered the min/max
    and the box reached the origin. Here the box must equal the one built from
    the frames the dataset actually keeps (the dirty frame excluded).
    """
    clean = _cloud()
    dirty = clean.copy()
    dirty[2, IDX[1], :] = 0.0
    x0, x1, y0, y1 = _hull(dirty)
    assert x0 > 0 and y0 > 0, 'a (0,0) target must not reach the image corner'
    keep = [i for i in range(len(clean)) if i != 2]
    expect = trd.roi_box_from_landmarks(
        clean[keep][:, IDX, :].reshape(-1, 2), W, H, PAD,
        crop_rule=trd.DEFAULT_CROP_RULE)
    assert (x0, x1, y0, y1) == expect


def test_valid_rows_matches_missing_frame_mask_row_for_row():
    """Parity BY CONSTRUCTION -- guard against a future re-implementation.

    ``valid_rows`` delegates to ``missing_frame_mask``; the explicit count is
    what keeps this test from being purely tautological.
    """
    pts = _cloud(n=12)
    pts[0] = 0.0                              # whole-row sentinel
    pts[3, IDX[7], :] = 0.0                   # one target at the origin
    pts[5, 0, :] = np.nan                     # a NON-target landmark unusable
    pts[7, IDX[2], :] = np.inf
    keep = rc.valid_rows(pts, LABELS)
    assert keep.shape[0] == 8                 # 4 of 12 frames unusable
    assert keep.shape[0] == int((~trd.missing_frame_mask(pts, IDX)).sum())


def test_valid_rows_only_guards_the_requested_landmark_set():
    """A (0,0) OUTSIDE the run's landmark set is not a reason to drop a row."""
    pts = _cloud()
    pts[1, 0, :] = 0.0                        # label 1: not in ANY preset
    assert rc.valid_rows(pts, LABELS).shape[0] == 6
    # but the same frame IS fatal once its label enters the set
    pts[1, 10, :] = 0.0                       # label 11 (mouth corner R)
    assert rc.valid_rows(pts, LABELS).shape[0] == 5
    assert rc.valid_rows(pts, (10, 21)).shape[0] == 6   # nostrils unaffected


def test_missing_frame_mask_raises_on_a_wrong_shape():
    with pytest.raises(ValueError, match='expected'):
        trd.missing_frame_mask(np.zeros((3, 10, 2), np.float32), IDX)


# --------------------------------------------------------------------------- #
# hull_box -- the STORAGE box
# --------------------------------------------------------------------------- #
def test_hull_box_is_the_clip_box_of_a_single_window():
    pts = _cloud(n=4)                          # exactly one 4-frame window
    box = _hull(pts)
    expect = trd.roi_box_from_landmarks(pts[:, IDX, :].reshape(-1, 2), W, H, PAD,
                                        crop_rule=trd.DEFAULT_CROP_RULE)
    assert box == expect
    assert box[1] - box[0] == box[3] - box[2], 'the stored window box is square'


def test_hull_box_hardcoded_small_case():
    """A 100 x 50 px cloud: legacy keeps the aspect, square grows the short axis."""
    pts = np.zeros((4, trd.NUM_LANDMARKS, 2), np.float32)
    for i in IDX:
        pts[:, i, :] = (200.0, 250.0)
    pts[:, IDX[0], :] = (100.0, 200.0)
    # clip_seconds/fps make ONE 4-frame window -> the padded min/max box
    assert _hull(pts, crop_rule='box') == (80, 221, 190, 261)
    # ... and the square rule grows the 71 px height to the 141 px width
    sq = _hull(pts, crop_rule='square')
    assert sq == (80, 221, 155, 296)
    assert sq[1] - sq[0] == sq[3] - sq[2] == 141
    assert rc.box_contains(sq, (80, 221, 190, 261))


def test_hull_box_is_none_when_every_row_is_unusable():
    pts = _cloud(n=3)
    pts[:] = 0.0
    assert _hull(pts) is None


def test_hull_box_contains_every_kept_clip_box_at_every_stride():
    """The invariant the whole cache rests on (I2): any hop, any window.

    The loader may ask for ANY start offset, so containment is checked at stride
    1 -- the stride the hull is built at -- and the windows that overlap a
    sentinel frame are skipped exactly as the dataset skips them.
    """
    pts = _cloud(n=20, seed=3)
    pts[6] = 0.0
    pts[11, IDX[2], :] = 0.0
    hub = _hull(pts)
    bad = trd.missing_frame_mask(pts, IDX)
    n_checked = 0
    for start in range(0, len(pts) - int(CLIP_S * FPS) + 1):
        if bad[start:start + int(CLIP_S * FPS)].any():
            continue
        cb = trd.roi_box_from_landmarks(
            pts[start:start + int(CLIP_S * FPS)][:, IDX, :].reshape(-1, 2),
            W, H, PAD, crop_rule=trd.DEFAULT_CROP_RULE)
        n_checked += 1
        assert rc.box_contains(hub, cb), f'window at {start} escapes {hub}'
    assert n_checked > 4, 'the sweep must actually cover several windows'


def test_hull_box_is_the_same_for_every_hop():
    """Hop-independence: the hull is built at stride 1, so a hop is a subset."""
    pts = _cloud(n=20, seed=5)
    hub = _hull(pts)
    for hop in (1, 2, 3):
        for start in range(0, len(pts) - int(CLIP_S * FPS) + 1, hop):
            cb = trd.roi_box_from_landmarks(
                pts[start:start + int(CLIP_S * FPS)][:, IDX, :].reshape(-1, 2),
                W, H, PAD, crop_rule=trd.DEFAULT_CROP_RULE)
            assert rc.box_contains(hub, cb)


def test_box_contains_and_shift_box():
    assert rc.box_contains((0, 10, 0, 10), (2, 8, 2, 8))
    assert not rc.box_contains((0, 10, 0, 10), (-1, 8, 2, 8))
    assert rc.shift_box((10, 20, 30, 40), (5, 7)) == (5, 15, 23, 33)


# --------------------------------------------------------------------------- #
# cache identity
# --------------------------------------------------------------------------- #
def test_build_params_is_stable_and_names_the_landmark_set():
    p1 = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    p2 = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    assert p1 == p2
    assert p1['roi_landmarks_name'] == 'nose_mouth'
    assert p1['format_version'] == rc.CACHE_FORMAT_VERSION
    assert p1['valid_frame_rule'] == rc.VALID_FRAME_RULE


def test_cache_key_changes_when_a_frozen_field_changes():
    base = rc.cache_key(rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H))
    assert base.startswith('tirroi_nose_mouth_pad0.20_square_window-hull_'
                           'clip8s_src726x480_native_v3_')
    variants = [
        rc.build_params(RAW, SESSIONS, LABELS, 0.1, W, H),         # padding
        rc.build_params(RAW, SESSIONS, (10, 21), PAD, W, H),       # landmarks
        rc.build_params(RAW, SESSIONS, LABELS, PAD, 640, H),       # src width
        rc.build_params('/other/raw', SESSIONS, LABELS, PAD, W, H),  # corpus
        rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H,
                        crop_rule='box'),                           # geometry
        rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H,
                        clip_seconds=4.0),                          # window length
        rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H, fps=12.5),  # window length
    ]
    assert all(rc.cache_key(v) != base for v in variants)


def test_input_size_and_clip_stride_stay_out_of_the_key():
    """I3: they select or rescale, they never change a stored pixel."""
    p = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    assert 'input_size' not in p and 'clip_stride' not in p


def test_loader_params_covers_exactly_the_comparable_keys():
    want = rc.loader_params(RAW, SESSIONS, LABELS, PAD)
    assert set(want) == set(rc.COMPARE_KEYS)
    full = rc.build_params(RAW, SESSIONS, LABELS, PAD, 0, 0)
    assert want == {k: full[k] for k in rc.COMPARE_KEYS}


def test_loader_params_ignores_the_build_subset_but_not_the_corpus():
    """The key is a property of the CORPUS, so --subjects must not change it."""
    assert (rc.loader_params(RAW, SESSIONS, LABELS, PAD)
            == rc.loader_params(RAW, SESSIONS, LABELS, PAD))
    subset = rc.loader_params(RAW, SESSIONS[:1], LABELS, PAD)
    assert subset['corpus'] != rc.loader_params(RAW, SESSIONS, LABELS, PAD)['corpus']


def test_write_and_read_params_round_trip(tmp_path):
    p = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    rc.write_params(tmp_path, p)
    assert rc.read_params(tmp_path) == p


def test_find_cache_returns_the_single_match(tmp_path):
    p = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    d = tmp_path / 'c1'
    rc.write_params(d, p)
    assert rc.find_cache(tmp_path, rc.loader_params(RAW, SESSIONS, LABELS, PAD)) == d
    rc.check_params_compatible(d, p)                      # must not raise


def test_find_cache_raises_a_field_diff_when_nothing_matches(tmp_path):
    rc.write_params(tmp_path / 'c1',
                    rc.build_params(RAW, SESSIONS, LABELS, 0.2, W, H))
    with pytest.raises(ValueError) as exc:
        rc.find_cache(tmp_path, rc.loader_params(RAW, SESSIONS, LABELS, 0.1))
    msg = str(exc.value)
    assert 'roi_padding' in msg and 'Closest existing cache' in msg


def test_find_cache_refuses_an_ambiguous_match(tmp_path):
    want = rc.loader_params(RAW, SESSIONS, LABELS, PAD)
    p = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    rc.write_params(tmp_path / 'c1', p)
    rc.write_params(tmp_path / 'c2', p)
    with pytest.raises(ValueError, match='refusing to guess'):
        rc.find_cache(tmp_path, want)


def test_find_cache_rejects_a_missing_out_root(tmp_path):
    with pytest.raises(FileNotFoundError, match='out_root does not exist'):
        rc.find_cache(tmp_path / 'nope', rc.loader_params(RAW, SESSIONS, LABELS, PAD))


def test_check_params_compatible_raises_on_a_diff(tmp_path):
    rc.write_params(tmp_path, rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H))
    with pytest.raises(ValueError, match='built with DIFFERENT parameters'):
        rc.check_params_compatible(
            tmp_path, rc.build_params(RAW, SESSIONS, LABELS, 0.1, W, H))


# --------------------------------------------------------------------------- #
# shard I/O
# --------------------------------------------------------------------------- #
def _payload(n_frames=4, side=6, with_landmarks=True):
    p = {'frames': np.zeros((n_frames, side, side, 3), np.uint8),
         'box': np.asarray([10, 10 + side, 20, 20 + side], np.int32),
         'session': 'S001_T1',
         'video': '/fake/T1.wmv',
         'n_frames': n_frames}
    if with_landmarks:
        p['landmarks'] = np.zeros((n_frames, trd.NUM_LANDMARKS, 2), np.float32)
    return p


def test_shard_write_then_read_round_trip(tmp_path):
    path = rc.write_shard(tmp_path, 'S001_T1', _payload())
    assert path == rc.shard_path(tmp_path, 'S001_T1')
    assert path.is_file()
    sh = rc.read_shard(path)
    assert sh['session'] == 'S001_T1'
    assert sh['n_frames'] == 4
    assert sh['box'] == (10, 16, 20, 26)
    assert sh['frames'].shape == (4, 6, 6, 3)
    assert sh['landmarks'].shape == (4, trd.NUM_LANDMARKS, 2)
    # the PID-staged temp file must not survive the os.replace
    assert list((tmp_path / rc.SUBDIR_TMP).glob('*.npz')) == []


def test_read_shard_reports_missing_landmarks_as_none(tmp_path):
    path = rc.write_shard(tmp_path, 'S002_T1', _payload(with_landmarks=False))
    assert rc.read_shard(path)['landmarks'] is None


def test_scan_counts_cached_skipped_and_missing(tmp_path):
    rc.write_shard(tmp_path, 'S001_T1', _payload())
    rc.write_skip(tmp_path, 'S002_T1', 'missing_video')
    out = rc.scan(tmp_path, [{'session': 'S001_T1'}, {'session': 'S002_T1'},
                             {'session': 'S003_T1'}])
    assert (out['cached'], out['skipped'], out['missing']) == (1, 1, 1)
    assert out['missing_names'] == ['S003_T1']
    assert out['bytes'] > 0


def test_write_skip_records_the_reason(tmp_path):
    path = rc.write_skip(tmp_path, 'S009_T1', 'undecodable_video')
    assert json.loads(path.read_text()) == {'session': 'S009_T1',
                                            'reason': 'undecodable_video'}


def test_build_manifest_summarises_the_directory(tmp_path):
    p = rc.build_params(RAW, SESSIONS, LABELS, PAD, W, H)
    rc.write_shard(tmp_path, 'S001_T1', _payload(with_landmarks=False))
    rc.write_skip(tmp_path, 'S002_T1', 'missing_ir_features')
    m = rc.build_manifest(tmp_path, SESSIONS, p)
    assert (m['n_ok'], m['n_skipped'], m['n_missing']) == (1, 1, 0)
    assert m['key'] == rc.cache_key(p)
    assert (tmp_path / rc.MANIFEST_NAME).is_file()
    by_name = {e['session']: e for e in m['entries']}
    assert by_name['S001_T1']['has_landmarks'] is False
    assert by_name['S002_T1']['reason'] == 'missing_ir_features'


# --------------------------------------------------------------------------- #
# Fix A: zero-copy NPZ memmap slicing, strided-before-resize, DataLoader flags
# --------------------------------------------------------------------------- #
def test_inspect_shard_and_memmap_slice_match_read_shard_byte_for_byte(tmp_path):
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 256, size=(24, 18, 16, 3), dtype=np.uint8)
    payload = _payload(n_frames=24, side=16)
    payload['frames'] = frames
    payload['box'] = np.asarray([10, 26, 20, 38], np.int32)
    path = rc.write_shard(tmp_path, 'S001_T1', payload, compress=False)

    idx = rc.inspect_shard(path)
    assert not idx.compressed
    assert idx.shape == (24, 18, 16, 3)
    assert idx.dtype == np.dtype(np.uint8)
    assert idx.box == (10, 26, 20, 38)
    assert idx.n_frames == 24
    assert idx.data_offset > 0

    mm = rc.open_frames_memmap(idx)
    try:
        ref = rc.read_shard(path)['frames']
        assert np.array_equal(mm[2:22], ref[2:22])
        assert np.array_equal(mm[2:22:4], ref[2:22:4])
    finally:
        mm._mmap.close()


def test_inspect_shard_marks_compressed_npz_and_refuses_memmap(tmp_path):
    rng = np.random.default_rng(11)
    payload = _payload(n_frames=8, side=10)
    payload['frames'] = rng.integers(0, 256, size=(8, 10, 10, 3), dtype=np.uint8)
    path = rc.write_shard(tmp_path, 'S001_T1', payload, compress=True)

    idx = rc.inspect_shard(path)
    assert idx.compressed
    with pytest.raises(ValueError, match='compressed'):
        rc.open_frames_memmap(idx)


@pytest.mark.parametrize('compress', [False, True])
def test_dataset_strided_clip_frames_and_resize_are_bit_identical(
        tmp_path, monkeypatch, compress):
    """Strided-before-resize + memmap (uncompressed) and fallback (compressed)
    produce bit-identical tensors to loading all frames then striding."""
    import collections
    import torch

    rng = np.random.default_rng(19)
    n_frames, side = 40, 32
    frames = rng.integers(0, 256, size=(n_frames, side, side, 3), dtype=np.uint8)
    box = (100, 100 + side, 80, 80 + side)
    payload = {
        'frames': frames,
        'box': np.asarray(box, np.int32),
        'session': 'S001_T1',
        'video': '/fake/T1.wmv',
        'n_frames': n_frames,
    }
    rc.write_shard(tmp_path, 'S001_T1', payload, compress=compress)

    # Minimal stub dataset instance bypassing raw-corpus discovery
    ds = object.__new__(trd.BP4DPlusTIRRespDataset)
    ds.roi_cache_root = str(tmp_path)
    ds._cache_src_hw = (480, 726)
    ds._shard_lru = 2
    ds._shards = collections.OrderedDict()
    ds._shard_indices = {}
    ds._shard_mmap_lru = 64
    ds._shard_mmaps = collections.OrderedDict()
    ds._shard_mmaps_pid = -1
    ds.input_size = 16
    ds.roi_padding = 0.0
    ds.crop_rule = trd.CROP_RULE_SQUARE
    ds.target_idx = np.asarray([l - 1 for l in trd.TARGET_LANDMARKS], np.int64)
    # Landmarks sitting safely inside the [100..132, 80..112] hull; make frame 3
    # (an UN-STRIDED frame when stride=4!) push the box wider to prove the box
    # still comes from ALL 20 frames, not only the strided 5.
    ir = np.full((n_frames, trd.NUM_LANDMARKS, 2), 116.0, dtype=np.float32)
    ir[:, :, 1] = 96.0
    ir[7, ds.target_idx[0]] = (104.0, 84.0)
    ir[7, ds.target_idx[1]] = (128.0, 108.0)
    ds._ir_cache = {'S001_T1': ir}
    ds.entries = [{'session': 'S001_T1', 'frame_start': 4, 'frame_end': 24}]
    ds.respiration_clip = lambda idx, normalized=True: np.zeros(80, np.float32)

    if not compress:
        # Uncompressed shards must NEVER invoke full-shard read_shard
        monkeypatch.setattr(
            rc, 'read_shard',
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('read_shard called on uncompressed shard')))

    full = ds._load(0, frame_stride=1, max_frames=None, load_resp=False)
    fast = ds._load(0, frame_stride=4, max_frames=5, load_resp=False)
    assert fast['_roi_box'] == full['_roi_box']
    assert torch.equal(fast['tir_video'], full['tir_video'][:, ::4][:, :5])

    # Pickle safety: __getstate__ must strip open memmaps
    state = ds.__getstate__()
    assert len(state['_shard_mmaps']) == 0


def test_make_data_loader_honors_num_workers_and_persistent_workers():
    import argparse
    import torch
    from runners._common import make_data_loader

    ds = torch.utils.data.TensorDataset(torch.randn(8, 2))
    args = argparse.Namespace(batch_size=2, distributed=False,
                              num_workers=4, pin_mem=False)
    val_loader = make_data_loader(args, ds, shuffle=False, drop_last=False,
                                  num_workers=0)
    assert val_loader.num_workers == 0
    assert val_loader.persistent_workers is False

    train_loader = make_data_loader(args, ds, shuffle=True)
    assert train_loader.num_workers == 4
    assert train_loader.persistent_workers is True
