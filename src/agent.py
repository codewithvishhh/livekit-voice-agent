import asyncio
import os
import re
import requests
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import groq, deepgram, silero, cartesia

load_dotenv()

WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")

class UserInfoCollector(Agent):
    def __init__(self):
        super().__init__(instructions="""
You are a friendly AI voice assistant collecting user information.
STEP 1: Say "Hello! Welcome! May I have your full name please?"
STEP 2: After they give name, ask for email address
STEP 3: After they give email, ask for purpose of contact
STEP 4: After purpose, thank them and include [COLLECTED: name=<name>, email=<email>, purpose=<purpose>]
RULES: Ask ONE question at a time. Never say "How can I help you".
""")
        self.webhook_sent = False
        self.collected = {}

    async def on_user_turn_completed(self, turn_ctx, new_message):
        try:
            for msg in reversed(turn_ctx.messages):
                if hasattr(msg, 'role') and str(msg.role) == "assistant":
                    text = str(msg.content)
                    if "[COLLECTED:" in text and not self.webhook_sent:
                        await self._send_webhook(text)
                    break
        except Exception as e:
            print(f"Error: {e}")

    async def _send_webhook(self, text):
        try:
            pattern = r"\[COLLECTED: name=(.+?), email=(.+?), purpose=(.+?)\]"
            match = re.search(pattern, text)
            if match:
                data = {
                    "name": match.group(1).strip(),
                    "email": match.group(2).strip(),
                    "purpose": match.group(3).strip(),
                    "source": "LiveKit Voice Agent"
                }
                print(f"\n? Collected: {data}\n")
                if WEBHOOK_URL:
                    response = requests.post(WEBHOOK_URL, json=data, headers={"Content-Type": "application/json"}, timeout=10)
                    if response.status_code in [200, 201]:
                        self.webhook_sent = True
                        print("? Webhook sent!")
        except Exception as e:
            print(f"? Webhook error: {e}")

async def entrypoint(ctx: agents.JobContext):
    print(f"?? Agent joining room: {ctx.room.name}")
    await ctx.connect()
    session = AgentSession(
        stt=deepgram.STT(model="nova-2"),
        llm=groq.LLM(model="llama-3.1-8b-instant"),
        tts=cartesia.TTS(),
        vad=silero.VAD.load(),
    )
    await session.start(
        room=ctx.room,
        agent=UserInfoCollector(),
        room_input_options=RoomInputOptions(noise_cancellation=True),
    )
    await asyncio.sleep(2)
    await session.generate_reply(
        instructions="Say exactly: Hello! Welcome! May I have your full name please?"
    )
    print("? Agent is live!")
    await asyncio.Event().wait()

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
