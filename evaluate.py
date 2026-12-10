import argparse
import os

import cv2
from py_sod_metrics import Smeasure, Emeasure, MAE, FmeasureV2, FmeasureHandler
from tqdm import tqdm


def calculate_metrics(gt_root, pred_root, save_path=None,
                      gt_dir='ground-truth', frame_group='all'):
    """Evaluate prediction PNGs with the canonical SOD metric definitions."""
    if not os.path.isdir(gt_root):
        raise FileNotFoundError(f'Ground-truth root does not exist: {gt_root}')
    if not os.path.isdir(pred_root):
        raise FileNotFoundError(f'Prediction root does not exist: {pred_root}')

    fm_metric = FmeasureV2(
        metric_handlers={
            'fm': FmeasureHandler(with_dynamic=True, with_adaptive=True, beta=0.3)
        }
    )
    sm_metric = Smeasure()
    em_metric = Emeasure()
    mae_metric = MAE()

    sequences = sorted(
        d for d in os.listdir(pred_root) if os.path.isdir(os.path.join(pred_root, d))
    )
    if not sequences:
        raise ValueError(f'No prediction sequences found in {pred_root}')
    print(f'Evaluating {len(sequences)} sequence(s)...')
    evaluated_frames = 0

    for seq in sequences:
        seq_pred_dir = os.path.join(pred_root, seq)
        seq_gt_dir = os.path.join(gt_root, seq, gt_dir)
        if not os.path.isdir(seq_gt_dir):
            raise FileNotFoundError(f'Ground-truth sequence directory missing: {seq_gt_dir}')

        img_names = sorted(f for f in os.listdir(seq_pred_dir) if f.endswith('.png'))
        if not img_names:
            raise ValueError(f'Prediction sequence contains no PNG frames: {seq_pred_dir}')

        for frame_idx, name in enumerate(tqdm(img_names, desc=f'Sequence: {seq}', leave=False)):
            if frame_group == 'first' and frame_idx != 0:
                continue
            if frame_group == 'rest' and frame_idx == 0:
                continue

            pred_path = os.path.join(seq_pred_dir, name)
            gt_path = os.path.join(seq_gt_dir, name)
            if not os.path.isfile(gt_path):
                raise FileNotFoundError(f'Ground-truth frame missing: {gt_path}')
            pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if pred is None:
                raise ValueError(f'Could not read prediction image: {pred_path}')
            if gt is None:
                raise ValueError(f'Could not read ground-truth image: {gt_path}')

            if pred.shape != gt.shape:
                print(f'Warning: resizing prediction {pred.shape} to ground truth {gt.shape}')
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

            fm_metric.step(pred=pred, gt=gt)
            sm_metric.step(pred=pred, gt=gt)
            em_metric.step(pred=pred, gt=gt)
            mae_metric.step(pred=pred, gt=gt)
            evaluated_frames += 1

    if evaluated_frames == 0:
        raise RuntimeError(f'No frames selected for evaluation (frame_group={frame_group})')
    print(f'Frame group: {frame_group}; evaluated frames: {evaluated_frames}')

    fm_results = fm_metric.get_results()['fm']
    f_curve = fm_results.get('fm', fm_results.get('dynamic'))
    adp_f = fm_results.get('adp', fm_results.get('adaptive'))
    sm_val = sm_metric.get_results()['sm']
    em_res = em_metric.get_results()['em']
    mae_val = mae_metric.get_results()['mae']

    print('\n' + '=' * 45)
    print(f'{"Metric":<20} | {"Value":<10}')
    print('-' * 35)
    print(f'{"S-measure (Sm)":<20} | {sm_val:.4f}')
    print(f'{"MAE":<20} | {mae_val:.4f}')
    if f_curve is not None:
        print(f'{"Max F-measure":<20} | {f_curve.max():.4f}')
        print(f'{"Mean F-measure":<20} | {f_curve.mean():.4f}')
    print(f'{"Adaptive F":<20} | {adp_f:.4f}')
    print(f'{"Max E-measure":<20} | {em_res["curve"].max():.4f}')
    print(f'{"Adaptive E":<20} | {em_res["adp"]:.4f}')
    print('=' * 45)

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_path, 'w') as f:
            f.write('Metric,Value\n')
            f.write(f'S-measure (Sm) ↑,{sm_val:.4f}\n')
            f.write(f'MAE ↓,{mae_val:.4f}\n')
            if f_curve is not None:
                f.write(f'Max F-measure ↑,{f_curve.max():.4f}\n')
                f.write(f'Mean F-measure ↑,{f_curve.mean():.4f}\n')
            f.write(f'Adaptive F ↑,{adp_f:.4f}\n')
            f.write(f'Max E-measure ↑,{em_res["curve"].max():.4f}\n')
            f.write(f'Adaptive E ↑,{em_res["adp"]:.4f}\n')
        print(f'Metrics saved to: {save_path}')


def main():
    parser = argparse.ArgumentParser(description='Evaluate SAM-CAP prediction PNGs')
    parser.add_argument('--gt_root', required=True, help='Dataset test root containing sequences')
    parser.add_argument('--pred_root', required=True, help='Prediction root containing sequences')
    parser.add_argument('--save_path', default=None, help='Optional metrics CSV path')
    parser.add_argument('--gt_dir', default='ground-truth', help='Ground-truth subdirectory name')
    parser.add_argument('--frame_group', choices=['all', 'first', 'rest'], default='all')
    args = parser.parse_args()
    calculate_metrics(
        args.gt_root, args.pred_root, args.save_path,
        gt_dir=args.gt_dir, frame_group=args.frame_group,
    )


if __name__ == '__main__':
    main()
