def test_project_imports():
    import main
    import utils

    assert callable(utils.get_file_paths)
