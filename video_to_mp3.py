# Convert Videos to Mp3
import os
import re
import subprocess

files = os.listdir("video")

for file in files:
    print(file)

    match = re.search(r"lec(\d+)", file)
    
    if match:
        tutorial_number = match.group(1)
        print(tutorial_number)
    else:
        print("Not found")
    subprocess.run(["ffmpeg","-i",f"video/{file}",f"audios/{tutorial_number}.mp3"])