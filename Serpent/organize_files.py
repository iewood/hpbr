import shutil
from pathlib import Path

def organize_current_directory():
    # This gets the exact directory where you run the script
    current_dir = Path.cwd()
    
    # The keywords to look for in the filename -> the subdirectory to move them to
    file_mapping = {
        "png": "images",
        "bumat": "bumat_files",
        "_res": "res_files",
        "dep": "dep_files"
    }

    moved_count = 0
    print(f"Scanning directory: {current_dir}")

    # Scan every item in the directory where you ran the script
    for file_path in current_dir.iterdir():
        
        # Ensure we are only looking at files (ignoring folders)
        if file_path.is_file():
            
            # Safety: Don't accidentally move the python script or Slurm outputs
            if file_path.name == "organize.py" or file_path.suffix in ['.sbatch', '.log', '.err']:
                continue
                
            # Check if any of our keywords are in the file's name
            for keyword, folder_name in file_mapping.items():
                if keyword.lower() in file_path.name.lower():
                    
                    # Define the path for the respective subdirectory
                    target_dir = current_dir / folder_name
                    
                    # Create the subdirectory if it doesn't already exist
                    target_dir.mkdir(exist_ok=True)
                    
                    # Move the file into the subdirectory
                    shutil.move(str(file_path), str(target_dir / file_path.name))
                    print(f"Moved: '{file_path.name}' -> '{folder_name}/'")
                    moved_count += 1
                    
                    # Stop checking other keywords for this specific file once it's moved
                    break 

    print(f"\nDone! Moved {moved_count} files.")

if __name__ == "__main__":
    organize_current_directory()