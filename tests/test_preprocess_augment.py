import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from preprocess_augment import prepare_dataset, preprocess_image


class PreprocessAugmentTests(unittest.TestCase):
    def test_preprocess_preserves_aspect_ratio_and_pads(self):
        image = np.full((20, 40, 3), 255, dtype=np.uint8)

        result = preprocess_image(image, size=32)

        self.assertEqual(result.shape, (32, 32, 3))
        np.testing.assert_array_equal(result[0, 0], (114, 114, 114))
        self.assertTrue(np.all(result[8:24, :, :] == 255))

    def test_dataset_splits_before_training_augmentation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            for class_name in ("ear", "noear"):
                class_dir = source / class_name
                class_dir.mkdir(parents=True)
                for index in range(10):
                    image = np.full((20 + index, 30, 3), index * 10, dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(class_dir / f"{index}.png"), image))

            output = root / "processed"
            counts = prepare_dataset(
                source,
                output,
                image_size=32,
                augmentations_per_image=2,
                seed=7,
            )

            self.assertEqual(counts, {"train": 48, "validation": 2, "test": 2})
            with (output / "manifest.csv").open(newline="", encoding="utf-8") as manifest_file:
                rows = list(csv.DictReader(manifest_file))
            self.assertEqual(len(rows), sum(counts.values()))
            self.assertEqual(
                sum(row["augmented"] == "True" and row["split"] != "train" for row in rows),
                0,
            )
            for row in rows:
                image = cv2.imread(str(output / row["output_path"]))
                self.assertEqual(image.shape, (32, 32, 3))

    def test_catflw_images_from_one_cat_stay_in_one_split(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            for class_name in ("ear", "noear"):
                class_dir = source / class_name
                class_dir.mkdir(parents=True)
                for subject_id in range(1, 6):
                    for frame_id in range(2):
                        image = np.full((16, 16, 3), subject_id * 10, dtype=np.uint8)
                        image_path = class_dir / f"{subject_id:08d}_{frame_id:03d}.png"
                        self.assertTrue(cv2.imwrite(str(image_path), image))

            output = root / "processed"
            prepare_dataset(source, output, image_size=16, augmentations_per_image=0, seed=3)

            with (output / "manifest.csv").open(newline="", encoding="utf-8") as manifest_file:
                rows = list(csv.DictReader(manifest_file))
            for class_name in ("ear", "noear"):
                for subject_id in range(1, 6):
                    group_rows = [
                        row
                        for row in rows
                        if row["class"] == class_name
                        and Path(row["source_path"]).stem.startswith(f"{subject_id:08d}_")
                    ]
                    self.assertEqual(len({row["split"] for row in group_rows}), 1)


if __name__ == "__main__":
    unittest.main()
