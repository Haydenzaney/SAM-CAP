import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

class TransformRGBD:
    def __init__(self):
        self.img_transform = None
        self.gt_transform = None
        self.depth_transform = None

    def __call__(self, images, depths, masks):
        if len(images) != len(masks) or len(depths) != len(masks):
            raise Exception("length are not equal among image, depth and masks.")
        if self.img_transform is None or self.gt_transform is None or self.depth_transform is None:
            return images, depths, masks
        
        new_images = []
        new_depths = []
        new_masks = []

        for image, depth, mask in zip(images, depths, masks):
            new_images.append(self.img_transform(image))
            new_depths.append(self.depth_transform(depth))
            new_masks.append(self.gt_transform(mask))
            
        new_images = torch.stack(new_images)
        new_depths = torch.stack(new_depths)
        new_masks = torch.stack(new_masks)

        return new_images, new_depths, new_masks

class TransformRGBD_train(TransformRGBD):
    def __init__(self,
                 img_size=256):
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.gt_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()])
        self.depth_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()])

class RGBDDataset(Dataset):
    # split = 'train' or 'test_all'
    def load_dvisal_split(self, split='train'):
        with open(os.path.join(self.data_root, split+'.txt'), mode='r') as f:
            subset = set(f.read().splitlines())
        return subset

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')

    def __len__(self):
        return self.frame_size

class RGBDTrnVideoDataset(RGBDDataset):
    def __init__(self, data_prefix, task,
                 img_size=256,
                 frame_num=10):
        self.videolists = []
        self.videoframes = {}
        self.task = task
        self.data_prefix = data_prefix
        self.frame_num = frame_num
        self.joint_transform = TransformRGBD_train(img_size=img_size)
        self.current_epoch = 0

        # Dataset-specific training layouts
        if task == 'RDVS':
            self.data_root = os.path.join(data_prefix, 'RDVS/train')
            self.im_dir, self.d_dir, self.gt_dir = 'rgb', 'Depth', 'ground-truth'
            vid_list = sorted([d for d in os.listdir(self.data_root)
                               if os.path.isdir(os.path.join(self.data_root, d))])
        elif task == 'VidSOD':
            self.data_root = os.path.join(data_prefix, 'vidsod_100/train')
            self.im_dir, self.d_dir, self.gt_dir = 'rgb', 'depth', 'gt'
            vid_list = sorted([d for d in os.listdir(self.data_root)
                               if os.path.isdir(os.path.join(self.data_root, d))])
        elif task == 'DViSal':
            self.data_root = os.path.join(data_prefix, 'DViSal_dataset', 'data')
            self.im_dir, self.d_dir, self.gt_dir = 'RGB', 'Depth', 'GT'
            vid_list = self.load_dvisal_split('train')
        else:
            raise ValueError('Dataset task not supported.')
        
        # Index aligned RGB, depth, and ground-truth frames
        for vid in vid_list:
            im_dir_path = os.path.join(self.data_root, vid, self.im_dir)
            gt_dir_path = os.path.join(self.data_root, vid, self.gt_dir)
            d_dir_path  = os.path.join(self.data_root, vid, self.d_dir)

            # Skip incomplete video directories
            if not all(os.path.exists(p) for p in [im_dir_path, gt_dir_path, d_dir_path]):
                print(f'[Warning] Video {vid} missing some dir, skipped.')
                continue

            try:
                # Ground-truth PNG names define the aligned frame sequence
                gt_files = [f for f in os.listdir(gt_dir_path) 
                            if f.endswith('.png') and not f.startswith('.')]
                gt_basenames = sorted(os.path.splitext(f)[0] for f in gt_files)

                # Index available RGB and depth files
                rgb_set = set(os.listdir(im_dir_path))
                d_set   = set(os.listdir(d_dir_path))
            except PermissionError:
                print(f'[Error] Permission denied in {vid}, skipped.')
                continue

            # Match RGB and depth files to each ground-truth basename
            aligned_rgb = []
            for base in gt_basenames:
                # RGB frames may be JPG or PNG
                rgb_name = None
                for ext in ['.jpg', '.png']:
                    cand = base + ext
                    if cand in rgb_set:
                        rgb_name = cand
                        break
                if rgb_name is None:
                    print(f'[Warn] {vid}: no RGB for GT {base}')
                    continue

                # Depth frames may be PNG or JPG
                d_name = None
                for ext in ['.png', '.jpg']:
                    cand = base + ext
                    if cand in d_set:
                        d_name = cand
                        break
                if d_name is None:
                    print(f'[Warn] {vid}: no Depth for GT {base}')
                    continue

                aligned_rgb.append(rgb_name)

            if len(aligned_rgb) >= 1:
                self.videoframes[vid] = aligned_rgb
                self.videolists.append(vid)
            else:
                print(f'[Warning] Video {vid} has no aligned frames, skipped.')
        print(f'[{task}] {len(self.videolists)} out of {len(vid_list)} videos accepted.')
        self.frame_size = len(self.videolists)

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def load_dvisal_split(self, split):
        """Read a sorted DViSal split from the dataset root."""
        split_file = os.path.join(self.data_prefix, 'DViSal_dataset', f'{split}.txt')
        if not os.path.exists(split_file):
            raise FileNotFoundError(f'DViSal split file not found: {split_file}')

        with open(split_file, 'r') as f:
            vid_list = [line.strip() for line in f if line.strip()]

        return sorted(vid_list)
    def __getitem__(self, idx):
        labels, images, depths = [], [], []
        video = self.videolists[idx]
        filenames = self.videoframes[video]
        num_actual = len(filenames)
        
        # Sample a contiguous clip, cycling short videos when necessary
        if self.frame_num != -1:
            if num_actual >= self.frame_num:
                if self.task == 'DViSal':
                    # DViSal has sparse annotations; sample a contiguous window per epoch
                    rng = np.random.RandomState(self.current_epoch)
                    max_start = num_actual - self.frame_num
                    start = rng.randint(0, max_start + 1)
                    frame_idxs = np.arange(start, start + self.frame_num)
                else:
                    # RDVS/VidSOD use stride-one clips with epoch-varying starts
                    # Combine the video hash and epoch for cross-worker consistency
                    seed = (abs(hash(video)) % (2**30)) ^ self.current_epoch
                    rng = np.random.RandomState(seed)
                    max_start = num_actual - self.frame_num
                    start = rng.randint(0, max_start + 1) if max_start > 0 else 0
                    frame_idxs = np.arange(start, start + self.frame_num)
            else:
                frame_idxs = np.array([i % num_actual for i in range(self.frame_num)])
        else:
            frame_idxs = np.arange(num_actual)

        # Load the sampled frames
        vid_path = os.path.join(self.data_root, video)
        for f_idx in frame_idxs:
            rgb_name = filenames[f_idx]              # e.g. '00000026.jpg'
            base = os.path.splitext(rgb_name)[0]     # '00000026'

            images.append(self.rgb_loader(os.path.join(vid_path, self.im_dir, rgb_name)))
            depths.append(self.binary_loader(os.path.join(vid_path, self.d_dir, base + '.png')))
            labels.append(self.binary_loader(os.path.join(vid_path, self.gt_dir, base + '.png')))
        
        ori_shape = (images[0].size[1], images[0].size[0])
        if self.joint_transform:
            images, depths, labels = self.joint_transform(images, depths, labels)
        
        return {
            'image': images, 'depth': depths, 'label': labels.squeeze(1),
            'file_name': [filenames[i] for i in frame_idxs],
            'video_name': video, 'frames': self.frame_num, 'ori_size': ori_shape
        }


class RGBDTestVideoDataset(RGBDDataset):
    def __init__(self, data_prefix, task, img_size=256):
        self.videolists = []
        self.data_prefix = data_prefix
        self.task = task
        self.img_size = img_size

        if task == 'RDVS':
            self.data_root = os.path.join(data_prefix, 'RDVS/test')
            self.im_dir, self.d_dir, self.gt_dir = 'rgb', 'Depth', 'ground-truth'
        elif task == 'VidSOD':
            self.data_root = os.path.join(data_prefix, 'vidsod_100/test')
            self.im_dir, self.d_dir, self.gt_dir = 'rgb', 'depth', 'gt'
        elif task == 'DViSal':
            self.data_root = os.path.join(data_prefix, 'DViSal_dataset')
            self.im_dir, self.d_dir, self.gt_dir = 'RGB', 'Depth', 'GT'
        else:
            raise ValueError('Dataset task not supported.')

        if task in ('RDVS', 'VidSOD'):
            self.videolists = sorted(
                d for d in os.listdir(self.data_root)
                if os.path.isdir(os.path.join(self.data_root, d))
            )
        else:
            self.videolists = self.load_dvisal_split('test_all')
            self.data_root = os.path.join(self.data_root, 'data')

        print(f'{len(self.videolists)} videos accepted in {self.data_root}.')
        self.frame_size = len(self.videolists)

    def load_dvisal_split(self, split):
        split_file = os.path.join(self.data_prefix, 'DViSal_dataset', f'{split}.txt')
        if not os.path.exists(split_file):
            raise FileNotFoundError(f'DViSal split file not found: {split_file}')
        with open(split_file, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    def get_datasets(self):
        for video in self.videolists:
            yield VideoReader(
                video,
                os.path.join(self.data_root, video, self.im_dir),
                os.path.join(self.data_root, video, self.d_dir),
                os.path.join(self.data_root, video, self.gt_dir),
                img_size=self.img_size,
            )


class VideoReader(RGBDDataset):
    def __init__(self, vid_name, im_root, d_root, gt_root, img_size=256):
        self.vid_name = vid_name
        self.im_root = im_root
        self.d_root = d_root
        self.gt_root = gt_root

        frames = sorted(
            frame for frame in os.listdir(im_root)
            if frame.endswith(('.png', '.jpg'))
        )
        gt_frames = set(os.listdir(gt_root))
        self.frames = [frame for frame in frames if frame.replace('.jpg', '.png') in gt_frames]
        if not self.frames:
            raise ValueError(f'No aligned RGB/GT frames found for test sequence {vid_name}')

        self.frame_size = len(self.frames)
        self.joint_transform = TransformRGBD_train(img_size=img_size)

    def __getitem__(self, idx):
        png_filename = self.frames[idx].replace('.jpg', '.png')
        image = self.rgb_loader(os.path.join(self.im_root, self.frames[idx]))
        depth = self.binary_loader(os.path.join(self.d_root, png_filename))
        label = self.binary_loader(os.path.join(self.gt_root, png_filename))
        shape = (image.size[1], image.size[0])

        if self.joint_transform:
            image, depth, label = self.joint_transform([image], [depth], [label])
            label = label.squeeze(1)

        return {
            'image': image,
            'depth': depth,
            'label': label,
            'shape': shape,
            'video_name': self.vid_name,
            'frame': png_filename,
        }
