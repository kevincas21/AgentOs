"""
AgentOS — service_manager.py  (v2)
Manages agent lifecycle. Exposes memory for CLI access.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Type

from core.agent_base import AgentBase
from core.message_bus import MessageBus
from core.llm_router import LLMRouter

logger = logging.getLogger(__name__)


class ServiceStatus:
    STOPPED  = "stopped"
    STARTING = "starting"
    RUNNING  = "running"
    STOPPING = "stopping"
    CRASHED  = "crashed"


class AgentService:
    def __init__(self, agent: AgentBase):
        self.agent = agent
        self.status = ServiceStatus.STOPPED
        self.started_at: Optional[datetime] = None
        self.stopped_at: Optional[datetime] = None
        self.crash_count = 0

    def to_dict(self) -> dict:
        return {
            "name": self.agent.NAME,
            "description": self.agent.DESCRIPTION,
            "version": self.agent.VERSION,
            "status": self.status,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "stopped_at": self.stopped_at.isoformat() if self.stopped_at else None,
            "crash_count": self.crash_count,
            "request_count": self.agent._request_count,
            "tools": self.agent.TOOLS,
            "capabilities": self.agent.CAPABILITIES,
        }


class ServiceManager:
    def __init__(self, llm_router: LLMRouter, message_bus: MessageBus, memory=None):
        self.llm_router = llm_router
        self.message_bus = message_bus
        self.memory = memory
        self._services: dict[str, AgentService] = {}
        self._registered_classes: dict[str, Type[AgentBase]] = {}
        logger.info("[ServiceManager] Ready")

    def register_class(self, agent_class: Type[AgentBase]):
        self._registered_classes[agent_class.NAME] = agent_class

    def register_classes(self, *classes: Type[AgentBase]):
        for c in classes: self.register_class(c)

    async def start_agent(self, name: str) -> bool:
        if name not in self._registered_classes:
            logger.error(f"[SM] '{name}' not registered.")
            return False
        if name in self._services and self._services[name].status == ServiceStatus.RUNNING:
            return True

        cls = self._registered_classes[name]
        agent = cls(llm_router=self.llm_router, message_bus=self.message_bus, memory=self.memory)
        svc = AgentService(agent)
        svc.status = ServiceStatus.STARTING
        self._services[name] = svc

        try:
            await agent.start()
            self.message_bus.register(name, agent)
            svc.status = ServiceStatus.RUNNING
            svc.started_at = datetime.now(timezone.utc)
            logger.info(f"[SM] Started: {name}")
            return True
        except Exception as e:
            svc.status = ServiceStatus.CRASHED
            svc.crash_count += 1
            logger.error(f"[SM] Failed to start {name}: {e}")
            return False

    async def stop_agent(self, name: str) -> bool:
        if name not in self._services:
            return False
        svc = self._services[name]
        svc.status = ServiceStatus.STOPPING
        try:
            await svc.agent.stop()
            self.message_bus.unregister(name)
            svc.status = ServiceStatus.STOPPED
            svc.stopped_at = datetime.now(timezone.utc)
            return True
        except Exception as e:
            svc.status = ServiceStatus.CRASHED
            logger.error(f"[SM] Error stopping {name}: {e}")
            return False

    async def restart_agent(self, name: str) -> bool:
        await self.stop_agent(name)
        await asyncio.sleep(0.3)
        return await self.start_agent(name)

    async def start_all(self):
        await asyncio.gather(*[self.start_agent(n) for n in self._registered_classes])

    async def stop_all(self):
        running = [n for n, s in self._services.items() if s.status == ServiceStatus.RUNNING]
        await asyncio.gather(*[self.stop_agent(n) for n in running])
        # Close the router's shared HTTP session cleanly
        close = getattr(self.llm_router, "close", None)
        if close:
            try:
                await close()
            except Exception:
                pass

    async def chat(self, agent_name: str, message: str, context: dict = None) -> str:
        result = await self.message_bus.send(
            sender="user", target=agent_name, content=message, context=context or {}
        )
        return result.response if result.success else f"[Error] {result.error}"

    def status(self) -> dict:
        return {
            "services": {n: s.to_dict() for n, s in self._services.items()},
            "registered": list(self._registered_classes.keys()),
            "llm_stats": self.llm_router.stats(),
            "bus": self.message_bus.status(),
        }

    def list_agents(self) -> list[dict]:
        result = []
        for name in self._registered_classes:
            if name in self._services:
                result.append(self._services[name].to_dict())
            else:
                result.append({
                    "name": name,
                    "status": ServiceStatus.STOPPED,
                    "description": self._registered_classes[name].DESCRIPTION,
                    "request_count": 0,
                    "capabilities": self._registered_classes[name].CAPABILITIES,
                })
        return result

    def get_agent(self, name: str) -> Optional[AgentBase]:
        svc = self._services.get(name)
        return svc.agent if svc and svc.status == ServiceStatus.RUNNING else None
