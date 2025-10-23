import os
import re

def natural_sort_key(text):
    """
    Sort key for natural sorting (numerical order)
    """
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]

def train_text_list_creation(data, fileName, label_txt):
    with open(f'{fileName}.txt', "a") as f:
        for i in data:
            test_label_list = os.listdir(f'labels/{label_txt}/{i}')
            # Sort files numerically
            test_label_list_sorted = sorted(test_label_list, key=natural_sort_key)
            
            for j in test_label_list_sorted:
                test_path = f'labels/{label_txt}/{i}/{j}\n'
                print("test_path: ", test_path)
                f.writelines(test_path)
    
    os.makedirs('splitfiles', exist_ok=True)

    with open(f'splitfiles/{fileName}.txt', 'a') as f:
        for i in data:
            label_folder_address = f'{label_txt}/{i}\n'
            f.writelines(label_folder_address)


# Main execution
labels_list = os.listdir("labels")
for label_txt in labels_list:
    single_folder_label_list = os.listdir(f'labels/{label_txt}')
    
    # Sort the folders numerically as well
    single_folder_label_list_sorted = sorted(single_folder_label_list, key=natural_sort_key)
    
    ratio = int(len(single_folder_label_list_sorted) * 0.25)
    test_data = single_folder_label_list_sorted[:ratio]
    train_data = single_folder_label_list_sorted[ratio:]

    train_text_list_creation(test_data, "testlist", label_txt)
    train_text_list_creation(train_data, "trainlist", label_txt)

print("File creation completed successfully!")
