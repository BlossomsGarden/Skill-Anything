"""Reconstruct complete native HaWoR observations without world-space infilling."""
from pathlib import Path
import argparse,inspect,json,os,shutil,sys,time
import numpy as np


def _camera_parameters(directory: Path, segments: list, frames: int) -> tuple[np.ndarray, ...]:
    from scipy.spatial.transform import Rotation

    translation = np.empty((frames, 3))
    root = np.empty((frames, 3))
    fingers = np.empty((frames, 45))
    shape = np.empty((frames, 10))
    direct = np.zeros(frames, dtype=bool)
    for segment in segments:
        ids = np.asarray(segment)
        if ids.ndim != 1 or not ids.size or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"Invalid HaWoR frame indices in {directory}")
        if np.any(ids < 0) or np.any(ids >= frames) or np.any(np.diff(ids) != 1) or direct[ids].any():
            raise ValueError(f"Invalid or overlapping HaWoR segment in {directory}: {ids}")
        path = directory / f"{ids[0]}_{ids[-1]}.json"
        data = json.loads(path.read_text())
        for name, target, dims in (
            ("init_trans", translation, (3,)),
            ("init_root_orient", root, (3, 3)),
            ("init_hand_pose", fingers, (15, 3, 3)),
            ("init_betas", shape, (10,)),
        ):
            values = np.asarray(data[name], dtype=float)
            if values.shape != (1, len(ids), *dims) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in {path}: {values.shape}")
            if dims[-2:] == (3, 3):
                values = Rotation.from_matrix(values.reshape(-1, 3, 3)).as_rotvec()
            target[ids] = values.reshape(len(ids), -1)
        direct[ids] = True
    if not direct.all():
        raise ValueError(f"Missing HaWoR frames in {directory}: {np.flatnonzero(~direct).tolist()}")
    return translation, root, fingers, shape, direct


def main() -> None:
    """Run native camera-space inference and reject incomplete bimanual tracks."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--native-root',required=True)
    options=parser.parse_args();source=Path(options.input);out=Path(options.output)
    native=Path(options.native_root);sys.path[0]=str(native);os.chdir(native)
    if not hasattr(inspect,'getargspec'):inspect.getargspec=inspect.getfullargspec
    for name,value in dict(bool=bool,int=int,float=float,complex=complex,object=object,str=str,unicode=str).items():
        if name not in np.__dict__:setattr(np,name,value)
    from lightning_utilities.core.imports import RequirementCache
    original=RequirementCache.__bool__
    RequirementCache.__bool__=lambda self: False if str(getattr(self,'requirement','')).startswith('transformers') else original(self)
    import torch
    from scripts.scripts_test_video.detect_track_video import detect_track_video
    from scripts.scripts_test_video.hawor_video import hawor_motion_estimation
    from hawor.utils.process import run_mano,run_mano_left
    from ego2skill.orchestration.tracking.hawor import wrist_from_joints
    cfg=json.loads((source/'tracking_config.json').read_text());info=json.loads((source/'input_report.json').read_text())
    n,fps=info['frames'],info['fps'];started=time.monotonic()
    work=out/'native'
    if work.exists():shutil.rmtree(work)
    (work/'input').mkdir(parents=True)
    (work/'input.mp4').symlink_to(cfg['video'])
    (work/'input/extracted_images').symlink_to(source/'all_frames',target_is_directory=True)
    args=argparse.Namespace(video_path=str(work/'input.mp4'),img_focal=cfg['focal_px'],input_type='file',
                            checkpoint=str(native/'weights/hawor/checkpoints/hawor.ckpt'))
    start,end,seq,files=detect_track_video(args)
    if len(files)!=n:raise ValueError('Native detector lost source frames')
    tracks=np.load(Path(seq)/f'tracks_{start}_{end}/model_tracks.npy',allow_pickle=True).item()
    detected=np.zeros((2,n),bool);scores=np.zeros((2,n));boxes=np.zeros((2,n,4))
    for track in tracks.values():
        rows=[r for r in track if r['det']]
        if not rows:continue
        side=int(np.mean([float(np.asarray(r['det_handedness']).reshape(-1)[0]) for r in rows])>=.5)
        for row in rows:
            fid=int(row['frame']);box=np.asarray(row['det_box']).reshape(-1)
            if not 0 <= fid < n or detected[side, fid]:
                raise ValueError(f"Invalid or duplicate detection: side={side}, frame={fid}")
            if box.size < 5 or not np.isfinite(box).all() or box[4] <= 0 or np.any(box[2:4] <= box[:2]):
                raise ValueError(f"Invalid hand box: side={side}, frame={fid}")
            detected[side, fid] = True
            scores[side, fid] = box[4]
            boxes[side, fid] = box[:4]
    if not detected.all():
        raise ValueError(f"Missing native detections [hand, frame]: {np.argwhere(~detected).tolist()}")
    chunks, focal = hawor_motion_estimation(args, start, end, seq)
    direct = np.zeros_like(detected)
    for i,(side,mano) in enumerate([('left',run_mano_left),('right',run_mano)]):
        folder=out/side;folder.mkdir(exist_ok=True)
        translation, root, fingers, shape, direct[i] = _camera_parameters(
            Path(seq) / "cam_space" / str(i), chunks[i], n
        )
        with torch.no_grad():
            tensors = [torch.tensor(values[None], dtype=torch.float32)
                       for values in (translation, root, fingers, shape)]
            body = mano(*tensors[:3], betas=tensors[3])
            joints = body['joints'][0].cpu().numpy()
            vertices = body['vertices'][0].cpu().numpy()
        wrist, usable = wrist_from_joints(joints, direct[i])
        usable &= np.isfinite(vertices).all(axis=(1,2))
        if not usable.all():
            raise ValueError(f"Invalid {side} MANO geometry at frames {np.flatnonzero(~usable).tolist()}")
        infilled=usable&~direct[i];box_filled=direct[i]&~detected[i]
        np.savez_compressed(folder/'wrist_track.npz',time=np.arange(n)/fps,poses=wrist,presence=usable,
            confidence=usable.astype(float),coordinate_frame='camera',camera_compensated=False,
            estimator='hawor',native_infiller=False,detected=detected[i],direct=direct[i],infilled=infilled,
            box_interpolated=box_filled,track_kind='hawor_wrist_palm')
        np.savez_compressed(folder/'all_hand_meshes.npz',**{side+'_joints':joints,side+'_vertices':vertices,
            side+'_valid':usable,side+'_detected':detected[i],side+'_direct':direct[i],
            side+'_infilled':infilled,side+'_box_interpolated':box_filled},coordinate_frame='camera')
        if side == 'left':
            root[:, 1:] *= -1
            fingers.reshape(n, 15, 3)[:, :, 1:] *= -1
        ids = np.flatnonzero(direct[i])
        np.savez_compressed(folder/'mano_parameters.npz',frame_ids=ids,global_orient=root[ids],hand_pose=fingers[ids],betas=shape[ids])
        report=dict(method='Native HaWoR detector/tracker + temporal MANO (camera space)',side=side,
            coordinate_frame='camera',camera_compensation=False,frames=n,valid_frames=np.flatnonzero(usable).tolist(),
            detected_frames=np.flatnonzero(detected[i]).tolist(),direct_frames=np.flatnonzero(direct[i]).tolist(),
            infilled_frames=np.flatnonzero(infilled).tolist(),invalid_frames=np.flatnonzero(~usable).tolist(),
            box_interpolated_frames=np.flatnonzero(box_filled).tolist(),focal_px=focal,elapsed_s=time.monotonic()-started,
            native_root=str(native),native_infiller=False,slam=False,
            limitations='Direct estimates do not verify handedness, visibility or physical contact',
            confidence_semantics='Finite usable estimate, not observation probability',annotation_reads=0)
        (folder/'reconstruction_timing.json').write_text(json.dumps(report,indent=2))
        (folder/'detections.json').write_text(json.dumps(dict(side=side,observed_indices=np.flatnonzero(detected[i]).tolist(),
            scores=scores[i].tolist(),boxes=boxes[i].tolist()),indent=2))


if __name__=='__main__':main()
