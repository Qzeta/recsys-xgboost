import os
import logging

def check_file_exists(path):
    if not os.path.exists(path):
        logging.error(f"文件不存在: {path}")
        raise FileNotFoundError(f"文件不存在: {path}")
    return True