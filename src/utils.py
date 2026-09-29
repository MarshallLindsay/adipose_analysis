import os

def get_czi_file_paths(path_data):
    """
    Get the file paths of the czi files in the data directory.
    """
    return [os.path.join(path_data, f) for f in os.listdir(path_data) if f.endswith('.czi')]

