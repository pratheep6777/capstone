import os

class FileManager:

    def show_files(self,path):
        return os.listdir(path)

    def file_count(self,path):
        return len(os.listdir(path))