# from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import AzureOpenAIEmbeddings
# from langchain_community.vectorstores import FAISS

# #step1 : load raw pdf
# DATA_PATH="data/"
# def load_pdf_files(data):
#     loader = DirectoryLoader(data,
#                              glob ='*.pdf',
#                              loader_cls=PyPDFLoader)
#     documents = loader.load()
#     return documents

# documents = load_pdf_files(data=DATA_PATH)
# # print("length of pdf pages:",len(documents))

# #step2 : create chunks
 
# def create_chunks(extracted_data):
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,
#                                                    chunk_overlap=50)
#     text_chunks = text_splitter.split_documents(extracted_data)
#     return text_chunks

# text_chunks=create_chunks(extracted_data=documents)
# # print("length of chunks:",len(text_chunks))


# Step 3: Vector embeddings using environment variables



# #step4 : store embbedings in FAISS
# DB_FAISS_PATH = "vectorstore/db_faiss"
# db = FAISS.from_documents(text_chunks, embbeding_model)
# db.save_local(DB_FAISS_PATH)


# print("Vector DB saved at:", DB_FAISS_PATH)









from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS

#step1 : load raw pdf
DATA_PATH="data/"
def load_pdf_files(data):
    loader = DirectoryLoader(data,
                             glob ='*.pdf',
                             loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

documents = load_pdf_files(data=DATA_PATH)
print("length of pdf pages:",len(documents))

#step2 : create chunks
 
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

text_chunks=create_chunks(extracted_data=documents)

embeddings  =  AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2023-05-15",
        model="text-embedding-ada-002",
        chunk_size=5  
    )
    
# embbeding_model = get_embbeding_model()




#step4 : store embbedings in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"

vectorstore  =  FAISS.from_documents(
    documents= text_chunks,
    embedding= embeddings,
    # persist_directory = "./Faiss"
)


vectorstore.save_local(DB_FAISS_PATH)


print("Vector DB saved at:", DB_FAISS_PATH)