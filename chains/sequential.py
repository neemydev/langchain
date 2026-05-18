from langchain_groq import ChatGroq 
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
 
from dotenv import load_dotenv
load_dotenv()

## groq = ChatGroq()
model = ChatOpenAI()
parser=StrOutputParser()

chain1 = (PromptTemplate.from_template("tell me a joke about {topic}") | model | parser )

chain2= (PromptTemplate.from_template("write a detailed report about {topic}") | model | parser | PromptTemplate.from_template("write a 5 pointer summary about this {text}") | model | parser)

output = chain2.invoke({"topic": "Tourism in Pakistan"})
print(output)

