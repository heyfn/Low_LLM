import torch
import psutil


class LayeredProfiler:
    def __init__(self, print_memory=False):
        self.profiling_time_dict = {}
        self.print_memory = print_memory
        self.min_free_mem = 1024*1024*1024*1024


    def add_profiling_time(self, item, time):

        if not item in self.profiling_time_dict:
            self.profiling_time_dict[item] = []

        self.profiling_time_dict[item].append(time)

        if self.print_memory:
            if torch.cuda.is_available():
                free_mem = torch.cuda.mem_get_info()[0]
                self.min_free_mem = min(self.min_free_mem, free_mem)
                print(f"free vmem @{item}: {free_mem/1024/1024/1024:.02f}GB, min free: {self.min_free_mem/1024/1024/1024:.02f}GB")
            else:
                # MPS / CPU: report system RAM via psutil
                vm = psutil.virtual_memory()
                free_mem = vm.available
                self.min_free_mem = min(self.min_free_mem, free_mem)
                print(f"free RAM @{item}: {free_mem/1024/1024/1024:.02f}GB, min free: {self.min_free_mem/1024/1024/1024:.02f}GB")

    def clear_profiling_time(self):
        for item in self.profiling_time_dict.keys():
            self.profiling_time_dict[item] = []

    def print_profiling_time(self):
        for item in self.profiling_time_dict.keys():
            print(f"total time for {item}: {sum(self.profiling_time_dict[item])}")

