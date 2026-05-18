from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser , PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

model = ChatOpenAI()

# Define a Pydantic model to structure the output of the sentiment classification

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="The sentiment of the feedback"
    )
pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)

# First we get the instructions for the model to classify the sentiment of the feedback
template= PromptTemplate(
    template="Classify the sentiment of this feedback: {feedback} \n {get_instructions}",
    input_variables=["feedback"],
    partial_variables={"get_instructions":pydantic_parser.get_format_instructions()})
# Then we create a chain that combines the prompt template, the model and the output parser to classify the sentiment
#  of the feedback and return it in a structured format defined by the Pydantic model.

classifier_chain =template | model | pydantic_parser


branch= RunnableBranch(
(lambda x:x.sentiment == "positive", PromptTemplate.from_template("Write a thank you message for this feedback: {feedback}") | model | StrOutputParser()), 
(lambda x:x.sentiment == "negative",PromptTemplate.from_template ("Write an apology message for this feedback: {feedback}") | model | StrOutputParser()),
RunnableLambda(lambda x: "Neutral feedback")
)

chain= classifier_chain | branch 

output = chain.invoke({"feedback": "I love this product!"})
print(output)

# print((classifier_chain.invoke({"feedback": "I love this product!"}).sentiment))



