import os

def clean_and_rename_files(folder_path):
    # Collect base names for .jpg and .txt files
    jpg_files = {os.path.splitext(f)[0] for f in os.listdir(folder_path) if f.endswith('.jpg')}
    txt_files = {os.path.splitext(f)[0] for f in os.listdir(folder_path) if f.endswith('.txt')}

    # Only keep base names that have both .jpg and .txt
    valid_base_names = jpg_files & txt_files

    # Delete unmatched files
    for f in os.listdir(folder_path):
        base, ext = os.path.splitext(f)
        if ext in ['.jpg', '.txt'] and base not in valid_base_names:
            os.remove(os.path.join(folder_path, f))

    # Sort valid base names
    sorted_base_names = sorted(valid_base_names)

    # Rename files sequentially
    for index, base_name in enumerate(sorted_base_names, start=1):
        new_base_name = f"{index:05d}"

        current_jpg = os.path.join(folder_path, f"{base_name}.jpg")
        current_txt = os.path.join(folder_path, f"{base_name}.txt")

        new_jpg = os.path.join(folder_path, f"{new_base_name}.jpg")
        new_txt = os.path.join(folder_path, f"{new_base_name}.txt")

        if os.path.exists(current_jpg):
            os.rename(current_jpg, new_jpg)
        if os.path.exists(current_txt):
            os.rename(current_txt, new_txt)

def process_main_folder(main_folder_path):
    for root, dirs, files in os.walk(main_folder_path):
        for dir_name in dirs:
            folder_path = os.path.join(root, dir_name)
            clean_and_rename_files(folder_path)

if __name__ == "__main__":
    main_folders = [
        "rgb-images/normal",
        "rgb-images/pickitem"
    ]

    for main_folder in main_folders:
        process_main_folder(main_folder)
        print(main_folder, "processed")
