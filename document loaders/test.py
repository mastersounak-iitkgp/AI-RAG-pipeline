import os
from langchain_community.document_loaders import TextLoader

# 1. Get the directory where test.py is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Build the absolute path to notes.txt (assuming it's in the same folder as test.py)
file_path = os.path.join(script_dir, "notes.txt")

# 3. Load the file
data = TextLoader(file_path)
docs = data.load()
print(docs[0].page_content)