import os
import requests
import json
from enum import Enum
from typing import List, Dict, Any, Optional

AWS_BEDROCK_ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com"
AWS_AUTH_TOKEN = os.getenv("AWS_AUTH_TOKEN") 
GEMINI_API_ENDPOINT = "https://generativelanguage.googleapis.com"
GEMINI_API_KEY = "" 

class AgentRole(Enum):
    """Defines the roles for each agent in the system."""
    CUSTOMER_SUPPORT = "customer_support"
    PRODUCT_CATALOG = "product_catalog"
    SHIPPING_INFO = "shipping_info"
    ORCHESTRATOR = "orchestrator"
    
class GeminiAPICaller:
    """Simulates calling a large language model like Gemini for tool use."""
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = f"{GEMINI_API_ENDPOINT}/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"

    def generate_content(self, user_prompt: str, tools: Optional[List[dict]] = None, tool_config: Optional[dict] = None) -> Dict[str, Any]:
        """
        Sends a request to the simulated Gemini API to decide on tool usage.
        This is a placeholder for a real API call.
        """
        print("[GeminiAPICaller] Requesting LLM to decide on an action...")

        payload = {
            "contents": [{"parts": [{"text": user_prompt}]}],
            "tools": tools,
            "tool_config": tool_config,
        }

        query_lower = user_prompt.lower()
        if "product" in query_lower or "stock" in query_lower:
            tool_call = {"tool_name": "select_agent", "parameters": {"agent_role": AgentRole.PRODUCT_CATALOG.value}}
        elif "shipping" in query_lower or "order" in query_lower:
            tool_call = {"tool_name": "select_agent", "parameters": {"agent_role": AgentRole.SHIPPING_INFO.value}}
        else:
            tool_call = {"tool_name": "select_agent", "parameters": {"agent_role": AgentRole.CUSTOMER_SUPPORT.value}}

        # The simulated response structure mimics the actual Gemini API's tool_code call response.
        simulated_response = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"tool_code_call": tool_call}
                        ]
                    }
                }
            ]
        }
        return simulated_response

class BaseAgent:
    """A foundational class for an AI agent."""
    def __init__(self, name: str, role: AgentRole, system_prompt: str, tools: Optional[List[dict]] = None):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.tools = tools or []
        
    def execute(self, user_query: str) -> str:
        """Executes the agent's logic for a given user query."""
        return f"[{self.name}]: {self.system_prompt}. Your query was: '{user_query}'"

class CustomerSupportAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="CustomerSupportAgent",
            role=AgentRole.CUSTOMER_SUPPORT,
            system_prompt="I can help you with general customer inquiries about products, returns, or billing. How can I assist you today?"
        )

class ProductCatalogAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="ProductCatalogAgent",
            role=AgentRole.PRODUCT_CATALOG,
            system_prompt="I am an expert on the product catalog. I can provide product details and check stock levels."
        )
        
    def get_product_details(self, product_id: str) -> Dict[str, Any]:
        """A tool to simulate fetching product data from a database."""
        print(f"[{self.name}] Executing tool 'get_product_details' for ID: {product_id}")
        return {"id": product_id, "name": "Example Product", "price": 99.99, "stock": 150}

class ShippingInfoAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="ShippingInfoAgent",
            role=AgentRole.SHIPPING_INFO,
            system_prompt="I can provide real-time information on the shipping status of your order. Please provide your order number for me to track."
        )

# --- Orchestration ---
class OrchestratorAgent(BaseAgent):
    def __init__(self, sub_agents: List[BaseAgent], api_caller: GeminiAPICaller):
        super().__init__(
            name="OrchestratorAgent",
            role=AgentRole.ORCHESTRATOR,
            system_prompt="I am the central orchestrator, responsible for routing your request to the most suitable sub-agent."
        )
        self.sub_agents = {agent.role.value: agent for agent in sub_agents}
        self.api_caller = api_caller
        self.tools.append({
            "function_declarations": [
                {
                    "name": "select_agent",
                    "description": "Selects the most appropriate agent to handle the user's query.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_role": {
                                "type": "string",
                                "description": "The role of the selected agent (e.g., 'customer_support', 'product_catalog', 'shipping_info')."
                            }
                        }
                    }
                }
            ]
        })
        
    def select_agent(self, agent_role: str) -> BaseAgent:
        """A tool that returns the selected agent."""
        return self.sub_agents[agent_role]

    def route_request(self, user_query: str) -> BaseAgent:
        """
        Routes the user's request using LLM reasoning (via API caller).
        """
        llm_response = self.api_caller.generate_content(
            user_prompt=user_query,
            tools=self.tools,
            tool_config={"function_calling_config": {"mode": "AUTO"}}
        )

        tool_call = llm_response['candidates'][0]['content']['parts'][0]['tool_code_call']
        agent_role_to_select = tool_call['parameters']['agent_role']
        
        return self.select_agent(agent_role_to_select)

def main():
    """Sets up and runs the multi-agent system."""
    print("Initializing Multi-Agent System...")
    
    api_caller = GeminiAPICaller(api_key=GEMINI_API_KEY)

    customer_support_agent = CustomerSupportAgent()
    product_catalog_agent = ProductCatalogAgent()
    shipping_info_agent = ShippingInfoAgent()
    
    orchestrator = OrchestratorAgent(
        sub_agents=[customer_support_agent, product_catalog_agent, shipping_info_agent],
        api_caller=api_caller
    )
    
    print("System ready. Type 'exit' to quit.")
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() == 'exit':
            break
            
        target_agent = orchestrator.route_request(user_input)
        print(f"[Orchestrator] Routing query to {target_agent.name}...")
        
        response = target_agent.execute(user_input)
        print(f"Agent Response: {response}")
        
if __name__ == "__main__":
    main()
