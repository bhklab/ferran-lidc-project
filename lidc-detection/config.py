from configparser import ConfigParser
config = ConfigParser()

config.add_section('main')
config.set('main', 'random_seed', '42')

config.add_section('data')
config.set('data', 'images_dir', '')
config.set('data', 'masks_dir', '')
config.set('data', 'train_number_of_crops', '20')
config.set('data', 'val_number_of_crops', '20')
config.set('data', 'batch_size', '2')

config.add_section('train')
config.set('train', 'logs_dir', 'logs')

with open('config.ini', 'w') as f:
    config.write(f)
