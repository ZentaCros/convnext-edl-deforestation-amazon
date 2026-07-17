import os
import gdown
from utils import log_change

def download_datasets():
    data_dir = "SOTA_Deforestation_PyTorch/data"
    os.makedirs(data_dir, exist_ok=True)
    
    # Paper Google Drive Links (Folder IDs)
    datasets = {
        "Amazon_Images": "1V4UdYors3m3eXaAHXgzPc99esjQOc3mq",
        "Cerrado_Images": "14Jsw0LRcwifwBSPgFm1bZeDBQvewI8NC",
        "Amazon_References": "15i04inGjme56t05gk98lXErSRgRnU30x",
        "Cerrado_References": "1n9QZA_0V0Xh8SrW2rsFMvpjonLNQPJ96"
    }
    
    log_change("Starting automated dataset fetch from Google Drive links...", "DATA")
    
    for name, folder_id in datasets.items():
        output_path = os.path.join(data_dir, name)
        log_change(f"Downloading {name}...", "DATA")
        try:
            # gdown download_folder logic
            gdown.download_folder(id=folder_id, output=output_path, use_cookies=False)
            log_change(f"Successfully downloaded {name} to {output_path}", "DATA")
        except Exception as e:
            log_change(f"Error downloading {name}: {e}", "ERROR")

if __name__ == "__main__":
    download_datasets()
