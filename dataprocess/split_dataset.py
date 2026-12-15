import os
import random
from shutil import copyfile

def get_file_list(path):
    file_list = []
    for root, dirs, files in os.walk(path):
        for file in files:
            file_list.append(os.path.join(root, file))
    return file_list

def shuffle_list(file_list):
    random.shuffle(file_list)
    return file_list

def split_data(file_list, training_ratio, validation_ratio):
    training_list = file_list[:int(len(file_list) * training_ratio)]
    validation_list = file_list[int(len(file_list) * training_ratio):
                                int(len(file_list) * (training_ratio + validation_ratio))]
    test_list = file_list[int(len(file_list) * (training_ratio + validation_ratio)):]
    return training_list, validation_list, test_list

def copy_files(file_list, output_path):
    for file in file_list:
        _, filename = os.path.split(file)
        output_file = os.path.join(output_path, filename)
        copyfile(file, output_file)

def copy_files_mask(file_list, output_path):
    for file in file_list:
        _, filename = os.path.split(file.replace('image', 'mask'))
        output_file = os.path.join(output_path, filename)
        print(file.replace('image', 'mask'), output_file)
        copyfile(file.replace('image', 'mask'), output_file)

def copy_files_distance(file_list, output_path):
    for file in file_list:
        _, filename = os.path.split(file.replace('image', 'distance'))
        output_file = os.path.join(output_path, filename)
        print(file.replace('image', 'distance'), output_file)
        copyfile(file.replace('image', 'distance'), output_file)

# def copy_files_boundary(file_list, output_path):
#     for file in file_list:
#         _, filename = os.path.split(file.replace('image', 'boundary'))
#         output_file = os.path.join(output_path, filename)
#         print(file.replace('image', 'boundary'), output_file)
#         copyfile(file.replace('image', 'boundary'), output_file)

def copy_files_centerline(file_list, output_path):
    for file in file_list:
        _, filename = os.path.split(file.replace('image', 'centerline'))
        output_file = os.path.join(output_path, filename)
        print(file.replace('image', 'centerline'), output_file)
        copyfile(file.replace('image', 'centerline'), output_file)

def main(input_path, output_path, training_ratio, validation_ratio, shuffle=True, to_file=True):
    # 获取文件列表
    file_list = get_file_list(input_path)
    # print(file_list)

    # 打乱文件列表
    if shuffle:
        file_list = shuffle_list(file_list)

    # 划分训练集和验证集
    training_list, validation_list, test_list = split_data(file_list, training_ratio, validation_ratio)
    # print('training list:', training_list)
    # print('validation list:', validation_list)
    # print('test list:', test_list)

    # 输出文件
    if to_file:
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        if not os.path.exists(os.path.join(output_path, "train/")):
            os.makedirs(os.path.join(output_path, "train/"))
        if not os.path.exists(os.path.join(output_path, "train/image/")):
            os.makedirs(os.path.join(output_path, "train/image/"))
        if not os.path.exists(os.path.join(output_path, "train/mask/")):
            os.makedirs(os.path.join(output_path, "train/mask/"))
        if not os.path.exists(os.path.join(output_path, "train/distance/")):
            os.makedirs(os.path.join(output_path, "train/distance/"))
        # if not os.path.exists(os.path.join(output_path, "train/boundary/")):
        #     os.makedirs(os.path.join(output_path, "train/boundary/"))
        if not os.path.exists(os.path.join(output_path, "train/centerline/")):
            os.makedirs(os.path.join(output_path, "train/centerline/"))
        if not os.path.exists(os.path.join(output_path, "valid/")):
            os.makedirs(os.path.join(output_path, "valid/"))
        if not os.path.exists(os.path.join(output_path, "valid/image/")):
            os.makedirs(os.path.join(output_path, "valid/image/"))
        if not os.path.exists(os.path.join(output_path, "valid/mask/")):
            os.makedirs(os.path.join(output_path, "valid/mask/"))
        if not os.path.exists(os.path.join(output_path, "valid/distance/")):
            os.makedirs(os.path.join(output_path, "valid/distance/"))
        # if not os.path.exists(os.path.join(output_path, "valid/boundary/")):
        #     os.makedirs(os.path.join(output_path, "valid/boundary/"))
        if not os.path.exists(os.path.join(output_path, "valid/centerline/")):
            os.makedirs(os.path.join(output_path, "valid/centerline/"))
        if not os.path.exists(os.path.join(output_path, "test/")):
            os.makedirs(os.path.join(output_path, "test/"))
        if not os.path.exists(os.path.join(output_path, "test/image/")):
            os.makedirs(os.path.join(output_path, "test/image/"))
        if not os.path.exists(os.path.join(output_path, "test/mask/")):
            os.makedirs(os.path.join(output_path, "test/mask/"))
        if not os.path.exists(os.path.join(output_path, "test/distance/")):
            os.makedirs(os.path.join(output_path, "test/distance/"))
        # if not os.path.exists(os.path.join(output_path, "test/boundary/")):
        #     os.makedirs(os.path.join(output_path, "test/boundary/"))
        if not os.path.exists(os.path.join(output_path, "test/centerline/")):
            os.makedirs(os.path.join(output_path, "test/centerline/"))
        print('train distance')
        copy_files_distance(training_list, os.path.join(output_path, "train/distance/"))
        # print('train boundary')
        # copy_files_boundary(training_list, os.path.join(output_path, "train/boundary/"))
        print('train image')
        copy_files(training_list, os.path.join(output_path, "train/image/"))
        print('train mask')
        copy_files_mask(training_list, os.path.join(output_path, "train/mask/"))
        print('train centerline')
        copy_files_centerline(training_list, os.path.join(output_path, "train/centerline/"))

        print('valid image')
        copy_files(validation_list, os.path.join(output_path, "valid/image/"))
        print('valid mask')
        copy_files_mask(validation_list, os.path.join(output_path, "valid/mask/"))
        print('valid distance')
        copy_files_distance(validation_list, os.path.join(output_path, "valid/distance/"))
        # print('valid boundary')
        # copy_files_boundary(validation_list, os.path.join(output_path, "valid/boundary/"))
        print('valid centerline')
        copy_files_centerline(validation_list, os.path.join(output_path, "valid/centerline/"))

        print('test image')
        copy_files(test_list, os.path.join(output_path, "test/image/"))
        # print('test boundary')
        # copy_files_boundary(test_list, os.path.join(output_path, "test/boundary/"))
        print('test mask')
        copy_files_mask(test_list, os.path.join(output_path, "test/mask/"))
        print('test distance')
        copy_files_distance(test_list, os.path.join(output_path, "test/distance/"))
        print('test centerline')
        copy_files_centerline(test_list, os.path.join(output_path, "test/centerline/"))

if __name__ == '__main__':
    input_path = "E:/03_TestData/LifespanData/DataTest/ISDataset/patch/image/"
    output_path = "E:/03_TestData/LifespanData/DataTest/ISDataset/patch/"
    training_ratio = 8 / 10
    validation_ratio = 1 / 10
    test_ratio = 1 / 10
    main(input_path, output_path, training_ratio, validation_ratio)