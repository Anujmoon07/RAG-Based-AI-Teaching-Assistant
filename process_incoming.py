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
