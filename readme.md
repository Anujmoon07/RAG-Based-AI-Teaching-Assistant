# How to use this RAG AI Teaching assistant on your own data
## Step 1 - Collect your Videos
Move all your video files to your video folder

## Step 2 - Convert videos to Mp3
Convert all the videos files to mp3 by running video_to_mp3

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




## Step 3 - Convert Mp3 to Json
Convert all the Mp3 files to Json by running mp3_to_json

import whisper
import torch
import os
import json

# 1. Device check
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Load model
model = whisper.load_model("base", device=device)

# 3. Read audio files
audio_files = os.listdir("audios")

# Create output folder if not exists
os.makedirs("jsons", exist_ok=True)

for file in audio_files:
    full_path = os.path.join("audios", file)

    if not os.path.exists(full_path):
        print(f"Error: Could not find file at {full_path}")
        continue

    print(f"Transcribing: {file}")

    # Remove extension for naming
    number = os.path.splitext(file)[0]

    result = model.transcribe(
        audio=full_path,
        language="en",
        fp16=False
    )

    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    # Correct dictionary format
    chunks_with_metadata = {
        "chunks": chunks,
        "full_text": result["text"]
    }

    # Save JSON
    output_file = f"jsons/{number}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, indent=4)

    print(f"Saved: {output_file}")



## Step 4 - Convert  the Json files to Vectors
Use the file preprocess_json to convert the json file to a Dataframe with Embedding and save it as a joblib pickel

import requests
import os 
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input": text_list
    })

    embedding = r.json()['embeddings']
    return embedding

jsons = os.listdir("jsons")
my_dict =[]
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
         content = json.load(f)
    print(f"Creating Embedding for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])
    
    for i,chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)
   
    
        

# print(my_dict)

df = pd.DataFrame.from_records(my_dict)
# Save the Dataframe
joblib.dump(df,"embedding.joblib")



## Step 5 - Prompt Generation and feeding to LLM
Read the joblib file and load it into the memory . then create a revelant prompt as per the user query and feed it to the LLM.

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import requests
import numpy as np
import joblib




def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input": text_list
    })

    embedding = r.json()['embeddings']
    return embedding


def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate",json={
        # "model":"deepseek-r1",
        "model":"llama3.2",
        "prompt": prompt,
        "stream":False
    })

    response = r.json()
    return response


df = joblib.load("embedding.joblib")

incoming_query = input("Ask the question: ")
question_embedding = create_embedding([incoming_query])[0]
# print(question_embedding)

# find the Similarity of question_embedding  with other similarity
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding'].shape))

similarities = cosine_similarity(np.vstack(df['embedding']),[question_embedding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:3]
# print(max_indx)
new_df = df .loc[max_indx]
# print(new_df[["number","text"]])

prompt = f''' I am teaching Artificial intelligence and neural network course .Here are video subtitle chunks containing video number ,the start time in secod,
end time in seconds , the text at that time 

{(new_df[["number","start","end","text"]]).to_json(orient = "records")}
-------------------------
"{incoming_query}"
User asked this question related to the video chunks , you have to answer where and how much
content is taught  in which video  ( in which video and at what timestamp )and guide the user to go to that
particular video . If the user ask unrelated question ,tell him you can only answer questions related to course
'''

with open ("prompt.txt","w") as f:
    f.write(prompt)


response = inference(prompt)["response"]

print(response)

with open ("response.txt","w") as f:
    f.write(response)
# for index,item in new_df.iterrows():
#     print(index,item['number'],item['text'],item['start'],item['end'])

