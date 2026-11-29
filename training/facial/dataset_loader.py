from pathlib import Path
from collections import defaultdict
import yaml

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class FacialDatasetLoader:
    """
    Indexes raw videos and frame sequences across UTA-RLDD, NTHU-DDD, and DrivFace
    into a unified manifest for feature extraction.

    Unified Class Mapping (matches config/facial.yaml):
        0: Alert
        1: Fatigued
        2: Drowsy
        3: Distracted
    """

    def __init__(self, config_path: str = "config/facial.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.raw_dir = Path(cfg["training"]["raw_data_dir"])
        self.class_names = {int(k): v for k, v in cfg["classes"].items()}

    def _load_uta_rldd(self) -> list[dict]:
        """
        Parses UTA-RLDD structure:
            UTA-RLDD/FoldX_partY/<subject_id>/<label>[_part].<ext>
        Maps: 0 -> Alert (0), 5 -> Fatigued (1), 10 -> Drowsy (2).
        """
        uta_dir = self.raw_dir / "UTA-RLDD"
        if not uta_dir.exists():
            return []

        label_map = {"0": 0, "5": 1, "10": 2}
        samples = []

        for file_path in sorted(uta_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in VIDEO_EXTS:
                continue

            stem = file_path.stem
            prefix = stem.split("_")[0]
            if prefix not in label_map:
                continue

            subject_id = f"uta_{file_path.parent.name}"
            fold_folder = file_path.parent.parent.name.lower()
            split = "val" if fold_folder.startswith("fold5") else "train"

            samples.append(
                {
                    "dataset": "UTA-RLDD",
                    "source_type": "video",
                    "paths": [str(file_path)],
                    "label": label_map[prefix],
                    "class_name": self.class_names[label_map[prefix]],
                    "subject_id": subject_id,
                    "clip_id": f"{subject_id}_{stem}",
                    "split": split,
                }
            )
        return samples

    def _load_nthu_ddd(self) -> list[dict]:
        """
        Parses Kaggle NTHU-DDD frame-folder structure:
            NTHU-DDD/notdrowsy/<subject>_<glasses>_<scenario>_<frame_num>_notdrowsy.jpg
            NTHU-DDD/drowsy/<subject>_<glasses>_<scenario>_<frame_num>_drowsy.jpg
        """
        nthu_dir = self.raw_dir / "NTHU-DDD"
        if not nthu_dir.exists():
            return []

        folder_label_map = {"notdrowsy": 0, "drowsy": 2}
        grouped_frames = defaultdict(list)

        for label_folder_name, label_id in folder_label_map.items():
            sub_dir = nthu_dir / label_folder_name
            if not sub_dir.exists():
                continue

            for img_path in sub_dir.iterdir():
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                parts = img_path.stem.split("_")
                if len(parts) >= 5:
                    subject = parts[0]
                    scenario_key = "_".join(parts[:3])
                    try:
                        frame_num = int(parts[3])
                    except ValueError:
                        frame_num = 0
                else:
                    subject = "unknown"
                    scenario_key = img_path.stem
                    frame_num = 0

                group_key = (label_id, subject, scenario_key)
                grouped_frames[group_key].append((frame_num, str(img_path)))

        samples = []
        all_subjects = sorted({k[1] for k in grouped_frames.keys()})
        val_subjects = set(all_subjects[-max(1, len(all_subjects) // 5) :]) if all_subjects else set()

        for (label_id, subject, scenario_key), frame_list in sorted(grouped_frames.items()):
            frame_list.sort(key=lambda x: x[0])
            ordered_paths = [p for _, p in frame_list]
            split = "val" if subject in val_subjects else "train"

            samples.append(
                {
                    "dataset": "NTHU-DDD",
                    "source_type": "image_sequence",
                    "paths": ordered_paths,
                    "label": label_id,
                    "class_name": self.class_names[label_id],
                    "subject_id": f"nthu_{subject}",
                    "clip_id": f"nthu_{scenario_key}_{label_id}",
                    "split": split,
                }
            )
        return samples

    def _load_drivface(self) -> list[dict]:
        """
        Parses UCI DrivFace images:
            YearMonthDay_subject_Driv_imNum_HeadPose.jpg
            e.g., 20130529_01_Driv_011_lr.jpg
        Maps:
            'lr' (looking-right) & 'lf' (looking-left) -> 3 (Distracted)
            'f'  (frontal)                             -> 0 (Alert)
        Reserves subject '04' for validation ('val') and '01'-'03' for 'train'.
        """
        driv_dir = self.raw_dir / "DrivImages"
        if not driv_dir.exists():
            return []

        pose_map = {"lr": 3, "lf": 3, "f": 0}
        grouped_frames = defaultdict(list)

        for img_path in driv_dir.rglob("*"):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            parts = img_path.stem.strip().split("_")
            if len(parts) < 5:
                continue

            date_str, subject, _, im_num_str, pose = parts[0], parts[1], parts[2], parts[3], parts[4].lower()
            if pose not in pose_map:
                continue

            try:
                im_num = int(im_num_str)
            except ValueError:
                im_num = 0

            label_id = pose_map[pose]
            group_key = (label_id, subject, f"{date_str}_{subject}_{pose}")
            grouped_frames[group_key].append((im_num, str(img_path)))

        samples = []
        for (label_id, subject, seq_key), frame_list in sorted(grouped_frames.items()):
            frame_list.sort(key=lambda x: x[0])
            ordered_paths = [p for _, p in frame_list]
            split = "val" if subject == "04" else "train"

            samples.append(
                {
                    "dataset": "DrivFace",
                    "source_type": "image_sequence",
                    "paths": ordered_paths,
                    "label": label_id,
                    "class_name": self.class_names[label_id],
                    "subject_id": f"driv_{subject}",
                    "clip_id": f"driv_{seq_key}",
                    "split": split,
                }
            )
        return samples

    def load_all(self) -> list[dict]:
        samples = []
        samples.extend(self._load_uta_rldd())
        samples.extend(self._load_nthu_ddd())
        samples.extend(self._load_drivface())
        return samples

    def summary(self, samples: list[dict]) -> None:
        print(f"\nTotal indexed clips/sequences: {len(samples)}")
        by_dataset = defaultdict(int)
        by_class = defaultdict(int)
        by_split = defaultdict(int)

        for s in samples:
            by_dataset[s["dataset"]] += 1
            by_class[f"{s['label']} ({s['class_name']})"] += 1
            by_split[s["split"]] += 1

        print("By Dataset:", dict(by_dataset))
        print("By Class:  ", dict(by_class))
        print("By Split:  ", dict(by_split))


if __name__ == "__main__":
    loader = FacialDatasetLoader()
    all_samples = loader.load_all()
    loader.summary(all_samples)