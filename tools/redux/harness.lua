-- Copyright 2026 Sergei Akhmatdinov (sakhmatd)
-- SPDX-License-Identifier: Apache-2.0
-- Headless test harness for PCSX-Redux.
-- Globals set via -exec before this file: STEPS (table), OUTDIR (string).
-- STEPS entries: {frame, 'press', 'CROSS', holdframes} | {frame, 'shot', 'name'}
--                {frame, 'dump', 'name', addr, size} | {frame, 'quit'}
-- A press goes to the pad in port 1. Prefix the button with the port number
-- for the other pad: {frame, 'press', '2:CROSS', holdframes}.
local frame = 0
local pending = {}
local B

-- 'CROSS' -> pad of port 1, 'CROSS'; '2:CROSS' -> pad of port 2, 'CROSS'.
local function padof(name)
  local port, btn = name:match('^(%d):(.+)$')
  return PCSX.SIO0.slots[tonumber(port or 1)].pads[1], btn or name
end

local function save(name, data)
  local f = Support.File.open(OUTDIR .. '/' .. name, 'TRUNCATE')
  f:write(data)
  f:close()
end

function LOG(line)
  local f = io.open(OUTDIR .. '/log.txt', 'a')
  f:write(line .. '\n'); f:close()
end

local function shot(name)
  local ss = PCSX.GPU.takeScreenShot()
  save(name .. '.raw', ss.data)
  save(name .. '.txt', tostring(tonumber(ss.width)) .. ' ' .. tostring(tonumber(ss.height)) .. ' ' .. tostring(tonumber(ss.bpp)))
end

local function dump(name, addr, size)
  local mem = PCSX.getMemPtr()
  local off = bit.band(addr, 0x1fffff)
  save(name, ffi.string(mem + off, size))
end

table.sort(STEPS, function(a, b) return a[1] < b[1] end)
local idx = 1

local function tick()
  frame = frame + 1
  FRAME = frame
  if EXAMBOT and BOT_ON then EXAMBOT(frame) end
  B = B or PCSX.CONSTS.PAD.BUTTON
  for k = #pending, 1, -1 do
    local p = pending[k]
    if frame >= p[2] then
      local pad, btn = padof(p[1])
      pad.clearOverride(B[btn]); table.remove(pending, k)
    end
  end
  while idx <= #STEPS and STEPS[idx][1] <= frame do
    local s = STEPS[idx]; idx = idx + 1
    if s[2] == 'press' then
      local pad, btn = padof(s[3])
      pad.setOverride(B[btn]); table.insert(pending, {s[3], frame + (s[4] or 6)})
    elseif s[2] == 'shot' then shot(s[3])
    elseif s[2] == 'dump' then dump(s[3], s[4], s[5])
    elseif s[2] == 'quit' then PCSX.quit(0)
    elseif s[2] == 'vram' then save(s[3], PCSX.GPU.getVRAM())
    elseif s[2] == 'save' then
      save(s[3], PCSX.createSaveState())
    elseif s[2] == 'load' then
      local f = Support.File.open(OUTDIR .. '/../' .. s[3], 'READ')
      PCSX.loadSaveState(f); f:close()
    elseif s[2] == 'lua' then s[3](frame)
    elseif s[2] == 'bot' then BOT_ON = s[3]
    end
  end
end
listener = PCSX.Events.createEventListener('GPU::Vsync', function()
  local ok, err = pcall(tick)
  if not ok then print('HARNESS ERROR: ' .. tostring(err)) end
end)
