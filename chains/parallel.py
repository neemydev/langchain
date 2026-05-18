from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

parser=StrOutputParser()
model = ChatOpenAI()
joke_chain = (
    PromptTemplate.from_template("tell me a joke about {topic}") | model | parser
)
poem_chain = (
    PromptTemplate.from_template("write a 2-line poem about {topic}") | model | parser
)

runnable = RunnableParallel(joke=joke_chain, poem=poem_chain)

merger= PromptTemplate.from_template(" Merge the both texts \n {joke} and \n  {poem} in  new line ") | model | parser

chain= runnable | merger 


output = chain.invoke({"topic": "Monkey"})
print(output)