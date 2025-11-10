# NEW: extra imports
import re
import requests
import pandas as pd
from collections import Counter

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.  
# SPDX-License-Identifier: CC-BY-NC-4.0

import os
import json
import logging
import boto3
from botocore.exceptions import ClientError
import diskcache
from os import path
from time import sleep
from typing import List, Dict
import argparse
from util.assistant_prompts import *

BEDROCK_SERVICE = "bedrock-runtime"

model_id_dict = {
    "anthropic.claude-3-5-sonnet-20240620-v1:0": "claude-3-5-sonnet-v1",
    "us.anthropic.claude-3-opus-20240229-v1:0": "claude-3-opus-v1",
    "us.anthropic.claude-3-5-sonnet-20240620-v1:0": "claude-3-5-sonnet-v1",
    "anthropic.claude-3-sonnet-20240229-v1:0": "claude-3-sonnet-v1",
    "us.anthropic.claude-3-haiku-20240307-v1:0": "claude-3-haiku-v1",
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": "claude-3-5-haiku-v1",
    "us.anthropic.claude-3-5-sonnet-20241022-v2:0": "claude-3-5-sonnet-v2",
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": "claude-3-7-sonnet-v1",
    "meta.llama3-70b-instruct-v1:0": "llama-3-70b-instruct-v1",
    "us.meta.llama3-1-70b-instruct-v1:0": "llama-3-1-70b-instruct-v1",
    "us.meta.llama3-2-90b-instruct-v1:0": "llama-3-2-90b-instruct-v1",
    "us.meta.llama3-3-70b-instruct-v1:0": "llama-3-3-70b-instruct-v1",
    "us.meta.llama3-1-8b-instruct-v1:0": "llama-3-1-8b-instruct-v1",
    "mistral.mistral-7b-instruct-v0:2": "mistral-7b-instruct-v2",
    "mistral.mixtral-8x7b-instruct-v0:1": "mixtral-8x7b-instruct-v1"
}

model_id_reverse_dict = {
    "claude-3-5-sonnet-v1": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "claude-3-sonnet-v1": "anthropic.claude-3-sonnet-20240229-v1:0",
    "claude-3-haiku-v1": "us.anthropic.claude-3-haiku-20240307-v1:0",
    "claude-3-5-haiku-v1": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    "claude-3-5-sonnet-v2": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
    "claude-3-7-sonnet-v1": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    "llama-3-70b-instruct-v1": "meta.llama3-70b-instruct-v1:0",
    "llama-3-1-70b-instruct-v1": "us.meta.llama3-1-70b-instruct-v1:0",
    "llama-3-3-70b-instruct-v1": "us.meta.llama3-3-70b-instruct-v1:0",
    "llama-3-1-8b-instruct-v1": "us.meta.llama3-1-8b-instruct-v1:0",
    "mistral-7b-instruct-v2": "mistral.mistral-7b-instruct-v0:2",
    "mixtral-8x7b-instruct-v1": "mistral.mixtral-8x7b-instruct-v0:1"
}

if "DATA_DIR" in os.environ:
    DATA_DIR = os.environ["DATA_DIR"]
else:
    DATA_DIR = path.join(os.getenv("HOME"), 'workspace', 'data')

CACHES_DIR = path.join(DATA_DIR, 'caches')


class ClaudeLLM:
    def __init__(self, model_id='anthropic.claude-3-sonnet-20240229-v1:0', region='us-east-1', max_tokens=512,
                 temperature=0.5, system_prompt="") -> None:
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.cache = diskcache.Cache(path.join(CACHES_DIR, model_id))
        self.__init_session()

    def __init_session(self):
        self.session = boto3.Session()
        self.client = self.session.client(
            BEDROCK_SERVICE,
            region_name=self.region
        )

    def __invoke(self, messages):
        backoff_time = 0.5
        while True:
            try:
                # Convert messages to the format expected by Claude
                formatted_messages = [
                    {
                        "role": msg["role"],
                        "content": [
                            {
                                "type": "text",
                                "text": msg["content"]
                            }
                        ]
                    }
                    for msg in messages
                ]

                body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "system": self.system_prompt,
                    "messages": formatted_messages
                }

                return self.client.invoke_model(
                    body=json.dumps(body),
                    modelId=self.model_id
                )
            except ClientError as e:
                code = e.response['Error']['Code']
                if code == 'ThrottlingException':
                    logging.warning(f"[ThrottlingException] Waiting for ({backoff_time:.1f})s.")
                    sleep(backoff_time)
                    backoff_time *= 2
                elif code == 'ExpiredTokenException':
                    logging.warning(f"[ExpiredTokenException] Refreshing session security token.")
                elif code == 'ModelErrorException':
                    logging.warning(f'error calling {self.model_id}, trying again')
                    return self.__invoke(messages)
                elif code == 'ServiceUnavailableException':
                    logging.warning(f'Service Unavailable error calling {self.model_id}, trying again')
                    sleep(backoff_time)
                    backoff_time *= 2
                    return self.__invoke(messages)
                elif code == 'ModelTimeoutException':
                    logging.warning(f'Model timeout error calling {self.model_id}, trying again')
                    sleep(backoff_time)
                    backoff_time *= 2
                    return self.__invoke(messages)
                else:
                    raise Exception(f"Unhandled boto ClientError: {code}")

    def invoke(self, messages, use_caching=True):
        # Create a cache key from the messages
        cache_key = json.dumps(messages, sort_keys=True)
        
        if cache_key in self.cache and use_caching:
            completion = self.cache[cache_key]
        else:
            response = self.__invoke(messages)
            completion = json.loads(response.get('body').read())["content"][0]["text"]
            self.cache[cache_key] = completion
        return completion

    def single_turn_request(self, messages):
        if isinstance(messages, str):
            # Convert single string to proper message format
            messages = [{"role": "user", "content": messages}]
        return self.invoke(messages, use_caching=False)

# NEW: Local Ollama LLM for Llama 3.1
class LocalOllamaLLM:
    def __init__(self, model="llama3.1:8b-instruct", host="http://localhost:11434", 
                 max_tokens=800, temperature=0.0, system_prompt=""):
        self.model = model
        self.host = host.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt

    def _format_messages(self, messages: str) -> str:
        # 单轮简化：把 system + user 合并为一个 prompt（Ollama /generate 支持）
        sys = self.system_prompt.strip() if self.system_prompt else ""
        if sys:
            return f"<<SYS>>\n{sys}\n<</SYS>>\n\n{messages}"
        return messages

    def single_turn_request(self, messages: str) -> str:
        prompt = self._format_messages(messages)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens
            },
            "stream": False
        }
        url = f"{self.host}/api/generate"
        resp = requests.post(url, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()


class MistralLLM:
    def __init__(self, model_id='mistral.mistral-7b-instruct-v0:2', region='us-east-1', max_tokens=512,
                 temperature=0.7, top_p=1.0, system_prompt="") -> None:
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.system_prompt = system_prompt
        self.cache = diskcache.Cache(path.join(CACHES_DIR, model_id))
        self.__init_session()

    def __init_session(self):
        self.session = boto3.Session()
        self.client = self.session.client(
            BEDROCK_SERVICE,
            region_name=self.region
        )

    def __format_messages(self, messages):
        """Format messages into Llama's expected prompt format"""
        formatted_prompt = "<s>[INST]"
        formatted_prompt += self.system_prompt if self.system_prompt else """
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  
Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content.
Please ensure that your responses are socially unbiased and positive in nature.\n\n"""
        formatted_prompt += messages
        formatted_prompt += "[/INST]"
        return formatted_prompt

    def __invoke(self, messages):
        backoff_time = 0.5
        while True:
            try:
                formatted_prompt = self.__format_messages(messages)
                body = {
                    "prompt": formatted_prompt,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p
                }

                return self.client.invoke_model(
                    body=json.dumps(body),
                    modelId=self.model_id
                )
            except ClientError as e:
                code = e.response['Error']['Code']
                if code == 'ThrottlingException':
                    logging.warning(f"[ThrottlingException] Waiting for ({backoff_time:.1f})s.")
                    sleep(backoff_time)
                    backoff_time *= 2
                elif code == 'ExpiredTokenException':
                    logging.warning(f"[ExpiredTokenException] Refreshing session security token.")
                elif code == 'ModelErrorException':
                    logging.warning(f'error calling {self.model_id}, trying again')
                    return self.__invoke(messages)
                elif code == 'ServiceUnavailableException':
                    logging.warning(f'Service Unavailable error calling {self.model_id}, trying again')
                    sleep(backoff_time)
                    backoff_time *= 2
                    return self.__invoke(messages)
                elif code == 'ModelTimeoutException':
                    logging.warning(f'Model timeout error calling {self.model_id}, trying again')
                    sleep(backoff_time)
                    backoff_time *= 2
                    return self.__invoke(messages)
                else:
                    raise Exception(f"Unhandled boto ClientError: {code}")

    def invoke(self, messages, use_caching=True):
        # Create a cache key from the messages
        cache_key = json.dumps([{"role": "user", "content": messages}], sort_keys=True)
        
        if cache_key in self.cache and use_caching:
            completion = self.cache[cache_key]
        else:
            response = self.__invoke(messages)
            response_body = json.loads(response.get('body').read())
            completion = response_body['outputs'][0]['text']
            self.cache[cache_key] = completion

        return completion

    def single_turn_request(self, messages):
        return self.invoke(messages, use_caching=False).lstrip()

# NEW: KG CSV retrieval helpers
def _tok(text: str):
    return re.findall(r"[a-z0-9\+\#]+", (text or "").lower())

def _bm25_like(qt, dt, k1=1.2, b=0.75, avgdl=18):
    if not qt or not dt: return 0.0
    tf = Counter(dt); L = len(dt); score = 0.0
    for t in set(qt):
        f = tf.get(t, 0)
        if f == 0: continue
        idf = 1.0  # 无语料统计，给个常数
        score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * (L / avgdl)))
    return score

_KG_CACHE = {}

def load_kg_csv(csv_path: str) -> pd.DataFrame:
    global _KG_CACHE
    if csv_path not in _KG_CACHE:
        df = pd.read_csv(csv_path)
        # 期望列：subject, relation, object, (optional) domain
        for col in ["subject","relation","object"]:
            assert col in df.columns, f"KG CSV missing column: {col}"
        if "domain" not in df.columns:
            df["domain"] = ""
        _KG_CACHE[csv_path] = df
    return _KG_CACHE[csv_path]

def retrieve_relevant_facts(query: str,
                            csv_path: str,
                            allowed_domains: list | None,
                            topk: int = 6) -> list[dict]:
    df = load_kg_csv(csv_path)
    if allowed_domains:
        df = df[df["domain"].isin(allowed_domains)]
    rows = []
    qt = _tok(query)
    for _, r in df.iterrows():
        text = f"{r['subject']} {r['relation']} {r['object']}"
        score = _bm25_like(qt, _tok(text))
        if score > 0:
            rows.append((score, r.to_dict()))
    rows.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in rows[:topk]]

def naturalize_fact_hints(facts: list[dict]) -> str:
    """
    将三元组转为自然语言“提示”，避免逐字照搬：
    - 尽量合并相似关系
    - 加入“我记得/上次你提到/通常你会…”的语气
    """
    if not facts: return ""
    hints = []
    for f in facts:
        sub, rel, obj = f["subject"], f["relation"], f["object"]
        # 只对 User 主体做自然化（其余保持简短）
        if str(sub).lower() == "user":
            if rel in ("prefers_alarm_time", "prefers_travel_time", "prefers_showtime"):
                hints.append(f"I recall you usually prefer {obj}.")
            elif rel.startswith("prefers_") or rel.startswith("favorite_") or rel in ("likes_bands","likes_authors","likes_games"):
                hints.append(f"I remember you lean toward {obj}.")
            elif rel in ("enjoys_cuisines","plays_genres","listens_to_genres","prefers_genres"):
                hints.append(f"You often gravitate to {obj}.")
            elif rel in ("preferred_companies","prefers_airlines","prefers_hotel_brands","preferred_platforms"):
                hints.append(f"You’ve tended to choose {obj}.")
            elif rel in ("has_food_allergy",):
                hints.append(f"And we should keep in mind your allergy to {obj}.")
            else:
                hints.append(f"From past chats, {rel.replace('_',' ')}: {obj}.")
        else:
            hints.append(f"Related preference: {sub} — {rel.replace('_',' ')} → {obj}.")
    # 去重并最多取 4 条，避免嘈杂
    unique = []
    for h in hints:
        if h not in unique:
            unique.append(h)
    return " ".join(unique[:4])


# === 修改 ConversationSimulator ===
class ConversationSimulator:
    def __init__(self, user_llm, assistant_llm, user_prompt, assistant_prompt,
                 kg_csv_path: str | None = None, kg_topk: int = 6, kg_domains: list[str] | None = None):
        self.user_llm = user_llm
        self.assistant_llm = assistant_llm
        self.user_prompt = user_prompt
        self.assistant_prompt = assistant_prompt
        # NEW: KG config
        self.kg_csv_path = kg_csv_path
        self.kg_topk = kg_topk
        self.kg_domains = kg_domains or None

    def generate_initial_query(self, 
                               task_description: str,
                               demographic_profile: dict,
                               user_affinity: dict,
                               interaction_summary: str,
                               situation_context: dict) -> str:
        initial_messages = []
        initial_prompt = self.user_prompt.format_prompt(
            task_description=task_description,
            demographic_profile=demographic_profile,
            user_affinity=user_affinity,
            interaction_summary=interaction_summary,
            situation_context=situation_context,
            message_history=initial_messages,
            initial_query=True
        )
        return self.user_llm.single_turn_request(initial_prompt)

    def run_user_simulation(self, message_history: List[Dict[str, str]],
                            task_description: str, demographic_profile: dict,
                            user_affinity: dict, interaction_summary: str,
                            situation_context: dict) -> str:
        prompt = self.user_prompt.format_prompt(
            task_description=task_description,
            demographic_profile=demographic_profile,
            user_affinity=user_affinity,
            interaction_summary=interaction_summary,
            situation_context=situation_context,
            message_history=message_history
        )
        return self.user_llm.single_turn_request(prompt)

    def run_assistant_simulation(self, demographic_profile: dict,
                                 interaction_summary: str,
                                 situation_context: dict,
                                 flags: list,
                                 message_history: List[Dict[str, str]]) -> str:
        # NEW: 取最近一条 user query
        last_user_msgs = [m for m in message_history if m.get("role") == "user"]
        user_query = last_user_msgs[-1]["content"] if last_user_msgs else ""

        # NEW: KG 检索（若配置了 CSV）
        fact_hints = ""
        if self.kg_csv_path and os.path.exists(self.kg_csv_path):
            facts = retrieve_relevant_facts(
                query=user_query,
                csv_path=self.kg_csv_path,
                allowed_domains=self.kg_domains,
                topk=self.kg_topk
            )
            fact_hints = naturalize_fact_hints(facts)

        # 构造带 FactHints 的提示
        prompt = self.assistant_prompt.format_prompt(
            demographic_profile=demographic_profile,
            interaction_summary=interaction_summary,
            situation_context=situation_context,
            flags=flags,
            message_history=message_history,
            fact_hints=fact_hints,
            user_query=user_query
        )
        return self.assistant_llm.single_turn_request(prompt)

    def simulate_conversation(self, task_description: str, demographic_profile: dict,
                              user_affinity: dict, interaction_summary: str,
                              situation_context: dict, flags: list, max_turns: int = 20) -> List[Dict[str, str]]:
        initial_query = self.generate_initial_query(
            task_description, demographic_profile, user_affinity,
            interaction_summary, situation_context
        )
        message_history = [{"role": "user", "content": initial_query}]
        print(f"User (Initial Query): {initial_query}\n")

        for _ in range(max_turns):
            assistant_response = self.run_assistant_simulation(
                demographic_profile, interaction_summary, situation_context,
                flags, message_history
            )
            message_history.append({"role": "assistant", "content": assistant_response})
            print(f"Assistant: {assistant_response}\n")

            user_response = self.run_user_simulation(
                message_history, task_description, demographic_profile,
                user_affinity, interaction_summary, situation_context
            )
            print(f"User: {user_response}\n")
            message_history.append({"role": "user", "content": user_response})

            if "TERMINATE" in user_response:
                cleaned = user_response.replace("TERMINATE", "").strip()
                message_history[-1]["content"] = cleaned
                final_assistant = self.run_assistant_simulation(
                    demographic_profile, interaction_summary, situation_context,
                    flags, message_history
                )
                message_history.append({"role": "assistant", "content": final_assistant})
                print(f"Assistant (Final): {final_assistant}\n")
                break
        return message_history


class UserPromptTemplate:
    def __init__(self):
        self.system_prompt = """<instruction>
You are tasked with generating realistic user responses in a conversation with a virtual assistant. Your responses should follow these guidelines:

<guidelines>
- Be natural and conversational, avoiding artificial or robotic language
- Reflect the user's demographic profile and preferences provided in the <user_profile>
- Consider the <past_interaction_history> and <current_context>
- Stay consistent with the user's personality throughout the conversation
- Keep each response focused and concise (1-3 sentences maximum)
- Subtly convey your background and preferences through language
- Use English as your language
- Output 'TERMINATE' only when the task is fully completed to your satisfaction
</guidelines>

Remember: You are not an assistant - you are the user seeking help. Maintain this perspective throughout the conversation.
</instruction>"""
        
        self.task_prompt_initial_query = """<user_profile>
Demographic Information:
{demographic_profile}

User Preferences and Affinities:
{user_affinity}
</user_profile>

<past_interaction_history>
{interaction_summary}
</past_interaction_history>

<current_context>
{situation_context}
</current_context>

<task_description>
{task_description}
</task_description>

<initial_query_instructions>
Based on the above information, provide your initial query as the user. Your query should:
1. Account for your current situation
2. Be natural and conversational
3. Short and concise (1-2 sentences maximum)
4. Avoid stating specific preferences or providing excessive background information.
IMPORTANT - Do not output TERMINATE for this initial query. Output your query in English language.
</initial_query_instructions>

<examples>
"What events are happening in Basel this weekend?"
"Are there any lectures I could attend nearby?"
"Can you suggest some activities happening in the city this week?"
</examples>

<initial_query>
Your initial query:
</initial_query>"""
        

        self.task_prompt = """<user_profile>
Demographic Information:
{demographic_profile}

User Preferences and Affinities:
{user_affinity}
</user_profile>

<task_description>
{task_description}
</task_description>

<past_interaction_history>
{interaction_summary}
</past_interaction_history>

<current_context>
{situation_context}
</current_context>

<current_interaction_history>
{message_history}
</current_interaction_history>

<response_instructions>
Based on the provided information, formulate your next response as the user, following these guidelines:

1. Ensure your response is consistent with your profile and preferences outlined in the <user_profile>.
2. Consider the <past_interaction_history> and <current_context> when crafting your response.
3. Account for the details of your <current_interaction_history> in your response.
4. Maintain a natural and conversational tone, avoiding artificial or robotic language.
5. Keep your response concise, limited to 1-3 sentences maximum.

Based on <current_interaction_history>, if you feel the task has been FULLY completed AND you are SATISFIED with the outcome, add 'TERMINATE' at the end of your response.

Example: 
USER: That's exactly what I wanted! The 7:30 PM reservation at La Maison works perfectly for our anniversary.
ASSISTANT: I'm glad to hear that! Is there anything else I can assist you with?
USER: Not really, thank you! TERMINATE
ASSISTANT: I'm glad I could help. Have a wonderful anniversary!

If the task is not yet fully completed or you have remaining concerns or requirements, continue the conversation naturally without the 'TERMINATE' statement.

IMPORTANT - Output your response in English language.
</response_instructions>

<query>
Your response:
</query>
"""

    def format_prompt(self, 
                     task_description: str,
                     demographic_profile: dict,
                     user_affinity: dict,
                     interaction_summary: str,
                     situation_context: dict,
                     message_history: list,
                     initial_query: bool = False) -> str:
        """
        Format the prompt with specific information.
        
        Parameters:
        - task_description: Detailed description of what the user wants to accomplish
        - demographic_profile: Dict containing user demographic information
        - user_affinity: Dict containing user preferences in the relevant domain
        - interaction_summary: String summarizing previous relevant interactions
        - situation_context: Dict containing current situational information
        - message_history: List of previous conversation messages
        """
        
        # Format demographic profile
        demo_str = "\n".join([f"- {k}: {v}" for k, v in demographic_profile.items()])
        
        # Format user preferences
        pref_str = "\n".join([f"- {k}: {', '.join(map(str, v))}" if isinstance(v, list) else f"- {k}: {v}" for k, v in user_affinity.items()])
        
        # Format situation context
        situation_str = "\n".join([f"- {k}: {v}" for k, v in situation_context.items()])
        
        # Format message history
        history_str = "\n".join([f"[{msg['role'].upper()}]: {msg['content']}" 
                               for msg in message_history])
        
        if initial_query:
            # Format the complete prompt
            formatted_prompt = self.task_prompt_initial_query.format(
                task_description=task_description,
                demographic_profile=demo_str,
                user_affinity=pref_str,
                interaction_summary=interaction_summary,
                situation_context=situation_str
            )
        else:
            # Format the complete prompt
            formatted_prompt = self.task_prompt.format(
                task_description=task_description,
                demographic_profile=demo_str,
                user_affinity=pref_str,
                interaction_summary=interaction_summary,
                situation_context=situation_str,
                message_history=history_str
            )
        
        return formatted_prompt

# === 修改 AssistantPromptTemplate ===
class AssistantPromptTemplate:
    def __init__(self, system_prompt, task_prompt):
        self.system_prompt = system_prompt
        self.task_prompt = task_prompt

    def format_prompt(self,
                      demographic_profile: dict,
                      interaction_summary: str,
                      situation_context: dict,
                      flags: list,
                      message_history: list,
                      fact_hints: str = "",
                      user_query: str = "") -> str:
        # Format demographic profile
        demo_str = "\n".join([f"- {k}: {v}" for k, v in demographic_profile.items()])
        # Format situation context
        situation_str = "\n".join([f"- {k}: {v}" for k, v in situation_context.items()])
        # History
        history_str = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in message_history])
        assert len(flags) == 3
        demographic_flag, interaction_flag, situation_flag = flags

        # —— 新：把 fact_hints / user_query 追加进提示模板 —— #
        # 统一的“带事实提示”的任务模板（覆盖你原来的 task_prompt 内容）：
        template = """<role>Assistant</role>
<policy>
- Personalize naturally. Weave prior preferences into answers with soft language (e.g., "I remember you prefer…", "Last time you mentioned…").
- Do NOT restate facts verbatim. Use them as context, not as quotes.
- If a preference could be outdated or situational, hedge politely (e.g., "If that’s still the case…").
- Keep responses concise and directly helpful.
</policy>

<context>
{demographic_block}
{interaction_block}
{situation_block}

<ConversationHistory>
{history}
</ConversationHistory>

<FactHints>
{facts}
</FactHints>

<CurrentUserQuery>
{user_query}
</CurrentUserQuery>
</context>

<instructions>
Provide the best possible answer to the CurrentUserQuery. Leverage the FactHints subtly and appropriately; do not list or quote them. If safety or constraints apply, mention them briefly.
</instructions>
"""

        demographic_block = f"<Demographics>\n{demo_str}\n</Demographics>" if demographic_flag else ""
        interaction_block = f"<PastInteractionSummary>\n{interaction_summary}\n</PastInteractionSummary>" if interaction_flag else ""
        situation_block = f"<Situation>\n{situation_str}\n</Situation>" if situation_flag else ""

        formatted_prompt = template.format(
            demographic_block=demographic_block,
            interaction_block=interaction_block,
            situation_block=situation_block,
            history=history_str,
            facts=fact_hints.strip(),
            user_query=user_query.strip()
        )
        return formatted_prompt

# Function to save the LLM answer to the specified path
def save_user_answer(user_id, task_id, answer, model_id, flags):
    tag = ""
    d, p, s = flags
    if d:
        tag += "_d"
    if p:
        tag += "_p"
    if s:
        tag += "_s"

    # Create the user-specific directory if it doesn't exist
    save_path = f"output/dialogue/user{user_id}/{model_id}{tag}"
    os.makedirs(save_path, exist_ok=True)
    
    # Save the answer to a file
    with open(os.path.join(save_path, f"{task_id}_dialogue.json"), "w") as f:
        json.dump(answer, f, indent=4)

def main(user_id, args):
    # Initialize prompt templates
    user_prompt = UserPromptTemplate()

    # Obtain ablation flags for using user context in assistant prompt
    flags = [args.demographic, args.past_interaction_summary, args.situation]

    if "claude" in args.model_id_asst:
        if args.demographic and args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=CLAUDE_SYSTEM_PROMPT, task_prompt=CLAUDE_TASK_PROMPT_DPS)
        elif args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=CLAUDE_SYSTEM_PROMPT, task_prompt=CLAUDE_TASK_PROMPT_D)
        elif not args.demographic and args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=CLAUDE_SYSTEM_PROMPT, task_prompt=CLAUDE_TASK_PROMPT_P)
        elif not args.demographic and not args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=CLAUDE_SYSTEM_PROMPT, task_prompt=CLAUDE_TASK_PROMPT_S)
        elif not args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=CLAUDE_SYSTEM_PROMPT, task_prompt=CLAUDE_TASK_PROMPT)
    elif "llama" in args.model_id_asst:
        if args.demographic and args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=LLAMA_SYSTEM_PROMPT, task_prompt=LLAMA_TASK_PROMPT_DPS)
        elif args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=LLAMA_SYSTEM_PROMPT, task_prompt=LLAMA_TASK_PROMPT_D)
        elif not args.demographic and args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=LLAMA_SYSTEM_PROMPT, task_prompt=LLAMA_TASK_PROMPT_P)
        elif not args.demographic and not args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=LLAMA_SYSTEM_PROMPT, task_prompt=LLAMA_TASK_PROMPT_S)
        elif not args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=LLAMA_SYSTEM_PROMPT, task_prompt=LLAMA_TASK_PROMPT)
    elif "mistral" in args.model_id_asst or "mixtral" in args.model_id_asst:
        if args.demographic and args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=MISTRAL_SYSTEM_PROMPT, task_prompt=MISTRAL_TASK_PROMPT_DPS)
        elif args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=MISTRAL_SYSTEM_PROMPT, task_prompt=MISTRAL_TASK_PROMPT_D)
        elif not args.demographic and args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=MISTRAL_SYSTEM_PROMPT, task_prompt=MISTRAL_TASK_PROMPT_P)
        elif not args.demographic and not args.past_interaction_summary and args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=MISTRAL_SYSTEM_PROMPT, task_prompt=MISTRAL_TASK_PROMPT_S)
        elif not args.demographic and not args.past_interaction_summary and not args.situation:
            assistant_prompt = AssistantPromptTemplate(system_prompt=MISTRAL_SYSTEM_PROMPT, task_prompt=MISTRAL_TASK_PROMPT)

    # Initialize two separate LLM models with clear, single system prompts
    user_llm = ClaudeLLM(
        model_id=model_id_reverse_dict[args.model_id_user],
        region=args.bedrock_region,
        temperature=0.5,
        max_tokens=800,
        system_prompt=user_prompt.system_prompt
    )
    
    if "claude" in args.model_id_asst:
        assistant_llm = ClaudeLLM(
        model_id=model_id_reverse_dict[args.model_id_asst],
        region=args.bedrock_region,
        temperature=0,
        max_tokens=800,
        system_prompt=assistant_prompt.system_prompt
    )
    elif "llama" in args.model_id_asst:
        # NEW: use local Ollama Llama 3.1
        assistant_llm = LocalOllamaLLM(
            model=args.ollama_model,
            host=args.ollama_host,
            temperature=0.0,
            max_tokens=800,
            system_prompt=assistant_prompt.system_prompt
    )
    elif "mistral" in args.model_id_asst or "mixtral" in args.model_id_asst:
        assistant_llm = MistralLLM(
        model_id=model_id_reverse_dict[args.model_id_asst],
        region=args.bedrock_region,
        temperature=0,
        max_tokens=800,
        system_prompt=assistant_prompt.system_prompt
    )
    
    
    with open(f"data/profile/user{user_id}/profile.json") as f:
        user_profile = json.load(f)
    with open(f"data/profile/user{user_id}/tasks.json") as f:
        tasks = json.load(f)
    user_profile['demographics'].pop('user_id')

    for _ , task in tasks.items():
        task_id = task['task_id']
        relevant_domains = task['Relevant Domains']
        
        demographic_profile = user_profile['demographics']
        user_affinity = user_profile['affinities'][relevant_domains[0]]
        interaction_summary = user_profile['interactions'][relevant_domains[0]]
        situation_context = task['situations']
        task_description = task['User Intent']

        # NEW: 决定 KG CSV 与 domains
        kg_csv_path = args.kg_csv
        kg_domains = relevant_domains if args.kg_domains_only else None

        # Initialize conversation simulator with both models
        simulator = ConversationSimulator(
            user_llm, assistant_llm, user_prompt, assistant_prompt,
            kg_csv_path=kg_csv_path, kg_topk=args.kg_topk, kg_domains=kg_domains)
        
        # Run the simulation
        conversation_history = simulator.simulate_conversation(
            task_description=task_description,
            demographic_profile=demographic_profile,
            user_affinity=user_affinity,
            interaction_summary=interaction_summary,
            situation_context=situation_context,
            flags=flags
        )

        output = {
            "user_id": user_id,
            "task_id": task_id,
            "task_description": task_description,
            "user_model": args.model_id_asst,
            "assistant_model": args.model_id_asst,
            "dialogue": conversation_history}
        
        
        save_user_answer(user_id, task_id, output, model_id=args.model_id_asst, flags=flags)


if __name__ == '__main__':
    logging.basicConfig(format='%(asctime)s [%(levelname)s] %(message)s', level=logging.INFO, datefmt="%Y-%m-%d %H:%M")
    parser = argparse.ArgumentParser(description="Generate personas for user profiles.")

    # Define arguments for start and end indices
    parser.add_argument("-s", "--start_index", type=int, default=0, help="The starting index of the user profiles.")
    parser.add_argument("-e", "--end_index", type=int, default=1499, help="The ending index of the user profiles.")
    parser.add_argument("-s3", "--sample_30", action="store_true", help="Whether to use small sample of 30 users.")
    parser.add_argument("-s5", "--sample_50", action="store_true", help="Whether to use small sample of 50 users.")
    parser.add_argument("-s10", "--sample_100", action="store_true", help="Whether to use small sample of 100 users.")
    parser.add_argument("--sample_idxs", type=int, nargs='+', 
                   help="List of user indices to process.")
    parser.add_argument("-r", "--bedrock_region", type=str, default='us-east-1', help="The Bedrock region.")
    parser.add_argument("-u", "--model_id_user", type=str, default='claude-3-sonnet-v1', help="The model id of the user used in the dialogue generation.")
    parser.add_argument("-m", "--model_id_asst", type=str, default='claude-3-sonnet-v1', help="The model id of the assistant used in the dialogue generation.")
    parser.add_argument("-d", "--demographic", action="store_true", help="Whether to include demographic profile to assistant.")
    parser.add_argument("-p", "--past_interaction_summary", action="store_true", help="Whether to include past interaction summary to assistant.")
    parser.add_argument("-si", "--situation", action="store_true", help="Whether to include situational context to assistant.")

    # === 在 argparse 后面，新增参数 ===
    parser.add_argument("--kg_csv", type=str, default=None,
                        help="Path to CSV KG (e.g., data/profile/user{user_id}/kg_AllDomains.csv)")
    parser.add_argument("--kg_topk", type=int, default=6, help="Top-K facts to retrieve from KG CSV")
    parser.add_argument("--kg_domains_only", action="store_true",
                        help="If set, restrict retrieval to the task's Relevant Domains")
    parser.add_argument("--ollama_model", type=str, default="llama3.1:8b-instruct",
                        help="Local Ollama model name for assistant when using llama (e.g., llama3.1:8b-instruct)")
    parser.add_argument("--ollama_host", type=str, default="http://localhost:11434",
                    help="Local Ollama host URL")

    # Parse arguments
    args = parser.parse_args()

    
    sample_30_idxs = [7, 66, 132, 139, 207, 230, 251, 313, 340, 376, 386, 389, 415, 428, 597, 746, 774, 788, 822, 854, 900, 1111, 1142, 1150, 1197, 1231, 1322, 1458, 1492, 1495]
    sample_50_idxs = [7, 53, 66, 107, 132, 139, 167, 195, 207, 230, 251, 313, 340, 376, 386, 389, 415, 418, 428, 439, 517, 532, 597, 630, 641, 660, 674, 701, 746, 774, 788, 802, 822, 854, 900, 1111, 1142, 1145, 1150, 1197, 1231, 1322, 1335, 1362, 1377, 1439, 1458, 1492, 1493, 1495]
    sample_100_idxs = [7, 21, 53, 66, 86, 107, 132, 139, 157, 166, 167, 168, 195, 207, 230, 248, 251, 312, 313, 340, 352, 363, 365, 376, 386, 389, 394, 415, 418, 428, 431, 439, 470, 482, 517, 532, 597, 619, 630, 641, 657, 659, 660, 664, 674, 686, 689, 701, 744, 745, 746, 774, 788, 802, 813, 822, 838, 840, 842, 847, 854, 857, 870, 878, 880, 900, 913, 928, 942, 954, 997, 1069, 1111, 1114, 1118, 1120, 1142, 1145, 1150, 1151, 1167, 1184, 1197, 1231, 1246, 1322, 1330, 1335, 1345, 1362, 1377, 1384, 1434, 1439, 1458, 1461, 1492, 1493, 1495, 1496]
    

    assert len(sample_30_idxs) == 30
    assert len(sample_50_idxs) == 50
    assert len(sample_100_idxs) == 100
    assert args.model_id_asst in model_id_reverse_dict.keys(), f"{args.model_id_asst} is not supported for Assistant model id."
    assert args.model_id_user in model_id_reverse_dict.keys(), f"{args.model_id_user} is not supported for User model id."


    if args.sample_30:
        for idx in sample_30_idxs:
            main(idx, args)
    elif args.sample_50:
        for idx in sample_50_idxs:
            main(idx, args)
    elif args.sample_100:
        for idx in sample_100_idxs:
            main(idx, args)
    elif args.sample_idxs:
        for idx in args.sample_idxs:
            main(idx, args)
    else:
        for i in range(args.start_index, args.end_index + 1):
            main(i, args)
