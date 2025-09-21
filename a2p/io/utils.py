import os


def rename(old_directory_path, new_directory_path):
    try:
        os.rename(old_directory_path, new_directory_path)
        print(f"Directory '{old_directory_path}' successfully renamed to '{new_directory_path}'")
    except OSError as e:
        print(f"Error renaming directory: {e}")
