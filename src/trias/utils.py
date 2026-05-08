# import os
# from datasets import load_dataset

# def custom_load_dataset(dataset_path, streaming=True):
#     def detect_format(path):
#         for ext in ['.parquet', '.csv', '.json', '.txt']:
#             if os.path.exists(path + ext):
#                 return ext[1:], path + ext
#         return None, None

#     train_format, train_file = detect_format(os.path.join(dataset_path, "train"))
#     val_format, val_file = detect_format(os.path.join(dataset_path, "val"))

#     if not train_file:
#         raise ValueError("Training file not found.")

#     if val_file and train_format != val_format:
#         raise ValueError("Train and validation files must have the same format")

#     data_files = {"train": train_file}
#     if val_file:
#         data_files["val"] = val_file

#     dataset = load_dataset(train_format, data_files=data_files, streaming=streaming)
#     return dataset


import glob
import os
from datasets import DatasetDict, IterableDatasetDict, load_dataset

try:
    from datasets import disable_progress_bars
except ImportError:
    from datasets import disable_progress_bar as disable_progress_bars

disable_progress_bars()

def custom_load_dataset(dataset_path, streaming=True, train_files=None):
    def detect_format(path):
        for ext in [".parquet", ".csv", ".json", ".txt"]:
            if os.path.exists(path + ext):
                return ext[1:], path + ext
        return None, None

    val_format, val_file = detect_format(os.path.join(dataset_path, "val"))

    if train_files:
        train_file_list = []
        for item in train_files.split(","):
            item = item.strip()
            matches = sorted(glob.glob(item))
            train_file_list.extend(matches if matches else [item])

        if not train_file_list:
            raise ValueError("No training shard files found.")

        train_format = os.path.splitext(train_file_list[0])[1].lstrip(".")
        train_file = train_file_list
    else:
        train_format, train_file = detect_format(os.path.join(dataset_path, "train"))
        if not train_file:
            raise ValueError("Training file not found.")

    if val_file and train_format != val_format:
        raise ValueError("Train and validation files must have the same format")

    dataset_cls = IterableDatasetDict if streaming else DatasetDict
    dataset = dataset_cls()
    dataset["train"] = load_dataset(
        train_format,
        data_files=train_file,
        split="train",
        streaming=streaming,
    )

    if val_file:
        dataset["val"] = load_dataset(
            val_format,
            data_files=val_file,
            split="train",
            streaming=streaming,
        )

    return dataset
