import asyncio
from unittest.mock import patch

import pytest

from ugv import web as m


def test_motors_off_never_opens_the_bus_and_refuses_to_drive(monkeypatch):
    monkeypatch.setenv("UGV_MOTORS", "off")

    async def check():
        controller = m.RobotController()
        with patch.object(m, "SMBus", side_effect=AssertionError("bus opened")):
            await controller.start()
        assert controller.bus is None
        assert controller.state.reason == "motors-off"
        assert controller.guard_thread is None and controller.motion_task is None
        with pytest.raises(RuntimeError, match="I2C unavailable"):
            controller._write({"fl": 800})

    asyncio.run(check())


def test_motors_on_by_default_still_requires_the_board(monkeypatch):
    monkeypatch.delenv("UGV_MOTORS", raising=False)

    async def check():
        controller = m.RobotController()
        with patch.object(m, "SMBus", side_effect=FileNotFoundError("/dev/i2c-1")):
            with pytest.raises(FileNotFoundError):
                await controller.start()

    asyncio.run(check())
