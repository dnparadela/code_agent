import json
from typing import Optional, TypedDict
from enum import Enum

from langchain_openai import AzureChatOpenAI
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain.agents import tool
from langchain_core.utils.function_calling import convert_to_openai_function
from langgraph.graph import StateGraph, END
from langchain_core.runnables.config import RunnableConfig
from langchain.prompts import ChatPromptTemplate
import argparse
from dotenv import load_dotenv

# Importar los agentes de otros scripts
from code_identification import code_identification_agent
from code_explanation import explain_code_agent
from code_modification import code_modification_agent

class MainState(TypedDict):
    user_query: str
    response: Optional[str]
    next: str

class MainActionEnum(str, Enum):
    CODE_IDENTIFICATION = 'code_identification'
    EXPLAIN_CODE = 'explain_code'
    CODE_MODIFICATION = 'code_modification'

class MainDecisionSchema(BaseModel):
    action: MainActionEnum = Field(..., description="The action to take: 'code_identification' to find specific code, 'explain_code' to explain functionalities, 'code_modification' to get recommendations on modifying code.")

# Cargar variables de entorno
load_dotenv()

# Inicializar el modelo
model = AzureChatOpenAI(
    deployment_name='gpt-4o-mini',
    model_name='gpt-4o-mini',
    azure_endpoint='https://vassopenaiswedencentral.openai.azure.com/',
    openai_api_version='2023-05-15',
    openai_api_key='4cafbe3155b046089ea1b4868066b1b6',
    openai_api_type='azure',
    temperature=0
)

@tool(args_schema=MainDecisionSchema)
def decide_flow(action: MainActionEnum) -> dict:
    """Decide the next action in the main flow."""
    return {'action': action}

# Convertir decide_flow para usarla con OpenAI
openai_decide_flow = convert_to_openai_function(decide_flow)
model_main = model.bind_functions(functions=[openai_decide_flow], function_call="auto")

# Definir el prompt para decidir el flujo
prompt_decide_flow = ChatPromptTemplate.from_messages([
    ("system", """You are an assistant that classifies user queries into predefined categories to determine the appropriate processing flow.
        Your task is to analyze the user's query and decide which action to take by calling the 'decide_flow' function.

        Use the 'decide_flow' function to communicate your decision:
        - If the user is seeking to find a specific code snippet, function, or location within the project, respond by calling 'decide_flow' with the action 'code_identification'.
        - If the user wants an explanation of how certain functionalities or features are implemented in the code, respond by calling 'decide_flow' with the action 'explain_code'.
        - If the user is requesting recommendations on how to modify certain functionalities in the code, respond by calling 'decide_flow' with the action 'code_modification'.

        **Specific Instructions**:
        1. Carefully read the user's query to understand their intent.
        2. Determine the most appropriate action based on the query.
        3. Respond by calling the 'decide_flow' function with the selected action.
        4. Do not include any additional text or explanations outside the function call.

        Next, you will receive the user's query to analyze."""),
    ("human", """User's query: "{user_query}"
        Remember to follow the instructions and use the 'decide_flow' function to provide your decision.""")
])

def decide_flow_node(state: dict) -> dict:
    user_query = state['user_query']
    
    # Ejecutar el prompt con el modelo
    prompt = prompt_decide_flow.format_prompt(user_query=user_query)
    messages = prompt.to_messages()
    response = model_main.invoke(messages)
    
    # Procesar la llamada a función
    function_call = response.additional_kwargs.get('function_call')
    if function_call:
        arguments_str = function_call['arguments']
        try:
            arguments = json.loads(arguments_str)
            action = arguments.get('action')
            if action == MainActionEnum.CODE_IDENTIFICATION.value:
                state['next'] = 'invoke_code_identification_flow'
            elif action == MainActionEnum.EXPLAIN_CODE.value:
                state['next'] = 'invoke_explain_code_flow'
            elif action == MainActionEnum.CODE_MODIFICATION.value:
                state['next'] = 'invoke_code_modification_flow'
            else:
                state['response'] = "Lo siento, no entendí tu solicitud."
                state['next'] = 'end'
        except json.JSONDecodeError:
            print("Error al analizar los argumentos de la función.")
            state['response'] = "Hubo un error al procesar tu solicitud."
            state['next'] = 'end'
    else:
        print("El asistente no hizo una llamada a función.")
        state['response'] = "No pude determinar cómo ayudarte con esa solicitud."
        state['next'] = 'end'
    
    return state

def invoke_code_identification_flow(state: dict) -> dict:
    user_query = state['user_query']
    code_id_input_state = {'user_query': user_query}
    code_id_result = code_identification_agent.invoke(code_id_input_state)
    response = code_id_result.get('response', '')
    state['response'] = response
    state['next'] = 'end'
    return state

def invoke_explain_code_flow(state: dict) -> dict:
    user_query = state['user_query']
    explain_code_input_state = {'user_query': user_query}
    explain_code_result = explain_code_agent.invoke(explain_code_input_state)
    response = explain_code_result.get('response', '')
    state['response'] = response
    state['next'] = 'end'
    return state

def invoke_code_modification_flow(state: dict) -> dict:
    user_query = state['user_query']
    code_mod_input_state = {'user_query': user_query}
    code_mod_result = code_modification_agent.invoke(code_mod_input_state)
    response = code_mod_result.get('response', '')
    state['response'] = response
    state['next'] = 'end'
    return state

node_dict_main = {
    'decide_flow_node': decide_flow_node,
    'invoke_code_identification_flow': invoke_code_identification_flow,
    'invoke_explain_code_flow': invoke_explain_code_flow,
    'invoke_code_modification_flow': invoke_code_modification_flow
}

main_graph = StateGraph(MainState)

for name in node_dict_main:
    main_graph.add_node(name, node_dict_main[name])

main_graph.add_conditional_edges('decide_flow_node', lambda x: x['next'], {
    'invoke_code_identification_flow': 'invoke_code_identification_flow',
    'invoke_explain_code_flow': 'invoke_explain_code_flow',
    'invoke_code_modification_flow': 'invoke_code_modification_flow',
    'end': END
})

main_graph.add_conditional_edges('invoke_code_identification_flow', lambda x: x['next'], {
    'end': END
})

main_graph.add_conditional_edges('invoke_explain_code_flow', lambda x: x['next'], {
    'end': END
})

main_graph.add_conditional_edges('invoke_code_modification_flow', lambda x: x['next'], {
    'end': END
})

main_graph.set_entry_point('decide_flow_node')
main_agent = main_graph.compile()

def main():
    parser = argparse.ArgumentParser(description='Ejecuta el agente principal con una consulta del usuario.')
    parser.add_argument('user_query', type=str, help='La consulta del usuario a procesar.')
    args = parser.parse_args()
    
    input_state = {'user_query': args.user_query}
    result_state = main_agent.invoke(input_state)
    response = result_state.get('response', '')
    if response:
        print(response)
    else:
        print("No se generó ninguna respuesta.")

if __name__ == '__main__':
    main()
