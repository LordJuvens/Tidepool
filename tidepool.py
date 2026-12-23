"""
Tidepool -- runnable application (pygame UI).

Run:  python tidepool.py

An open-ended artificial-life experiment. The window shows the world as
colored pixels on the left and honest live instrumentation on the right.
Nothing here authors higher-level behavior: the simulation is neutral
physics + evolution (see tidepool_sim.py). Whatever structure appears --
paths, barriers, enclosures, water-crossings, territories -- emerges, or
does not.

Controls
  Space ............ pause / resume
  [ / ] ............ slower / faster (sim ticks per frame)
  m ................ toggle MEMORY_ENABLED (live)
  e ................ export CSV into runs/batch_YYYYMMDD/
  r ................ reset with the current parameters
  click a pixel .... inspect that agent
  drag window edge . resize (layout is fully responsive)
The on-screen buttons do the same things; the parameter panel adjusts the
values a reset will use. Set `end tick` (0 = off) to auto-pause a run at
an exact tick -- handy for fixed-length batches (e.g. ten seeds x 5000).
Panel settings persist to tidepool_settings.json (next to this script) and
are restored on startup; delete the file to return to defaults.
"""

from __future__ import annotations
import os
import sys
import json
import numpy as np
import pygame
from dataclasses import asdict

from tidepool_sim import (Sim, Params, DEP_LOWER, DEP_RAISE,
                          OUT_MVX, OUT_MVY)

# ------------------------------------------------------------------ palette
BG        = (10, 10, 14)
PANEL     = (20, 20, 26)
PANEL2    = (28, 28, 36)
INK       = (214, 216, 222)
INK_DIM   = (140, 143, 152)
ACCENT    = (120, 200, 255)
GOOD      = (120, 220, 150)
WARN      = (240, 180, 90)
BTN       = (44, 46, 58)
BTN_HOT   = (66, 70, 88)
BTN_ON    = (60, 110, 90)
GRAPH_COLS = {
    "population": (120, 200, 255),
    "clusters":   (240, 180, 90),
    "deposits":   (220, 120, 200),
    "shelters":   (120, 220, 150),
}


class Button:
    __slots__ = ("rect", "label", "cb", "hot", "on")
    def __init__(self, rect, label, cb, on=False):
        self.rect = pygame.Rect(rect); self.label = label
        self.cb = cb; self.hot = False; self.on = on


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Tidepool")
        self.w, self.h = 1240, 780
        self.screen = pygame.display.set_mode((self.w, self.h), pygame.RESIZABLE)
        self.font  = pygame.font.SysFont("consolas,menlo,monospace", 14)
        self.fonts = pygame.font.SysFont("consolas,menlo,monospace", 12)
        self.fontb = pygame.font.SysFont("consolas,menlo,monospace", 17, bold=True)
        self.clock = pygame.time.Clock()

        self.speeds = [1, 2, 4, 8, 16, 32]
        self.speed_i = 1
        self.pending = Params()          # params a reset will apply
        self.memory_enabled = True
        # restore the previous session's panel configuration (crash-safe
        # convenience cache; the engine itself never reads this file)
        restored = self._load_settings()
        self.sim = Sim(self.pending, memory_enabled=self.memory_enabled)

        self.paused = False
        self._autopause_done = False     # end-tick pause fired for this run
        self.selected_id = None
        self.status = "restored previous panel settings" if restored else "ready"

        # adjustable parameters exposed in the reset panel:
        # (label, attr, step, min, max, format)
        self.param_defs = [
            ("seed",           "seed",              1,    0,   99999, "{:.0f}"),
            ("start pop",      "start_pop",         10,   2,    4000, "{:.0f}"),
            ("food regrow",    "food_regrow",       0.001, 0.0, 0.05, "{:.3f}"),
            ("fish regrow",    "fish_regrow",       0.001, 0.0, 0.05, "{:.3f}"),
            ("water cross",    "water_cross_cost",  0.25, 0.0,  10.0, "{:.2f}"),
            ("dep LOWER mag",  "deposit_lower_mag", 0.05, 0.0,   3.0, "{:.2f}"),
            ("dep RAISE mag",  "deposit_raise_mag", 0.1,  0.0,   6.0, "{:.2f}"),
            ("shelter bonus",  "shelter_bonus",     0.05, 0.0,   1.0, "{:.2f}"),
            ("mutation rate",  "mutation_rate",     0.01, 0.0,   0.5, "{:.3f}"),
            ("end tick",       "end_tick",          500,  0, 500000, "{:.0f}"),
        ]

    # --------------------------------------------------------------- layout
    def _layout(self):
        m = 12
        panel_w = 430
        grid_side = min(self.h - 2 * m, self.w - panel_w - 3 * m)
        grid_side = max(grid_side, 200)
        self.grid_rect = pygame.Rect(m, m, grid_side, grid_side)
        self.panel_rect = pygame.Rect(self.grid_rect.right + m, m,
                                      self.w - self.grid_rect.right - 2 * m,
                                      self.h - 2 * m)

    # --------------------------------------------------------------- actions
    def toggle_pause(self): self.paused = not self.paused
    def faster(self):
        self.speed_i = min(self.speed_i + 1, len(self.speeds) - 1)
        self._save_settings()

    def slower(self):
        self.speed_i = max(self.speed_i - 1, 0)
        self._save_settings()

    def toggle_memory(self):
        self.memory_enabled = not self.memory_enabled
        self.sim.MEMORY_ENABLED = self.memory_enabled
        self.status = "MEMORY_ENABLED = %s (live)" % self.memory_enabled
        self._save_settings()

    def do_reset(self):
        self.sim.reset(self.pending, memory_enabled=self.memory_enabled)
        self.selected_id = None
        self._autopause_done = False     # re-arm the end-tick pause
        self.paused = False              # a reset starts the new run
        self.status = "reset (seed=%d, memory=%s)" % (
            self.pending.seed, self.memory_enabled)
        self._save_settings()

    def do_export(self):
        # The engine builds folder, filename and header itself, reading seed
        # and memory state LIVE from the running Sim -- the UI labels nothing,
        # so the panel widgets can never mislabel a file.
        base = os.path.dirname(os.path.abspath(__file__))
        path = self.sim.export_csv(base)
        self.status = "exported " + os.path.relpath(path, base)

    def _advance(self, budget):
        """Step the sim up to `budget` ticks, honoring the end-tick pause.

        Pauses EXACTLY at p.end_tick (no overshoot at high speed) and only
        once per run, so pressing Space afterwards deliberately continues
        past it. Reset re-arms it.
        """
        for _ in range(budget):
            self.sim.step()
            if not self._autopause_done and self.sim.finished:
                self._autopause_done = True
                self.paused = True
                self.status = "auto-paused at end tick %d -- Space resumes" % self.sim.tick
                break

    def bump_param(self, attr, step, lo, hi, fmt):
        cur = getattr(self.pending, attr)
        val = cur + step
        val = min(max(val, lo), hi)
        if fmt.endswith("f}") and ".0f" not in fmt:
            val = round(val, 6)
        else:
            val = int(round(val))
        setattr(self.pending, attr, val)
        self._save_settings()

    # ------------------------------------------------- settings cache (JSON)
    def _settings_path(self):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tidepool_settings.json")

    def _save_settings(self):
        """Cache the panel configuration so a restart (or crash) comes back
        where you left off. Convenience only: the sim never reads it, and
        every export carries its own full provenance in the CSV header."""
        data = {"version": 1,
                "params": asdict(self.pending),
                "memory_enabled": bool(self.memory_enabled),
                "speed_i": int(self.speed_i)}
        path = self._settings_path()
        try:
            with open(path + ".tmp", "w") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(path + ".tmp", path)   # atomic swap, no torn files
        except OSError:
            pass                              # caching must never break the app

    def _load_settings(self):
        """Apply the cached configuration if present. Tolerates a missing or
        corrupt file and unknown / missing keys (e.g. older versions):
        anything unusable silently falls back to the defaults."""
        try:
            with open(self._settings_path()) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        saved = data.get("params", {})
        ref = Params()
        for k, v in (saved.items() if isinstance(saved, dict) else ()):
            if hasattr(ref, k):
                try:
                    setattr(self.pending, k, type(getattr(ref, k))(v))
                except (TypeError, ValueError):
                    pass
        self.memory_enabled = bool(data.get("memory_enabled", self.memory_enabled))
        try:
            self.speed_i = min(max(int(data.get("speed_i", self.speed_i)), 0),
                               len(self.speeds) - 1)
        except (TypeError, ValueError):
            pass
        return True

    # --------------------------------------------------------------- events
    def handle_event(self, e):
        if e.type == pygame.QUIT:
            self.running = False
        elif e.type == pygame.VIDEORESIZE:
            self.w, self.h = max(e.w, 760), max(e.h, 600)
            self.screen = pygame.display.set_mode((self.w, self.h), pygame.RESIZABLE)
        elif e.type == pygame.KEYDOWN:
            if e.key == pygame.K_SPACE: self.toggle_pause()
            elif e.key == pygame.K_LEFTBRACKET: self.slower()
            elif e.key == pygame.K_RIGHTBRACKET: self.faster()
            elif e.key == pygame.K_m: self.toggle_memory()
            elif e.key == pygame.K_e: self.do_export()
            elif e.key == pygame.K_r: self.do_reset()
            elif e.key == pygame.K_ESCAPE: self.selected_id = None
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            mx, my = e.pos
            # buttons first
            for b in self._buttons:
                if b.rect.collidepoint(mx, my):
                    b.cb(); return
            # otherwise a click in the grid selects an agent
            if self.grid_rect.collidepoint(mx, my):
                N = self.sim.p.grid
                cx = int((mx - self.grid_rect.x) / self.grid_rect.w * N)
                cy = int((my - self.grid_rect.y) / self.grid_rect.h * N)
                cx = min(max(cx, 0), N - 1); cy = min(max(cy, 0), N - 1)
                aid = self.sim.agent_at(cy, cx)
                self.selected_id = aid
                self.status = ("selected agent %d" % aid) if aid is not None \
                    else "no agent there"

    # --------------------------------------------------------------- drawing
    def text(self, s, x, y, color=INK, font=None):
        font = font or self.font
        self.screen.blit(font.render(s, True, color), (x, y))

    def draw_grid(self):
        img = self.sim.render_rgb()                 # (y, x, 3)
        surf = pygame.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
        surf = pygame.transform.scale(surf, (self.grid_rect.w, self.grid_rect.h))
        self.screen.blit(surf, self.grid_rect.topleft)
        pygame.draw.rect(self.screen, (60, 60, 72), self.grid_rect, 1)
        # highlight the selected agent's cell
        if self.selected_id is not None:
            i = self.sim.agent_index_by_id(self.selected_id)
            if i is not None:
                N = self.sim.p.grid
                cs = self.grid_rect.w / N
                gx = self.grid_rect.x + self.sim.pos[i, 1] * cs
                gy = self.grid_rect.y + self.sim.pos[i, 0] * cs
                pad = 3
                pygame.draw.rect(self.screen, (255, 255, 255),
                                 (gx - pad, gy - pad, cs + 2 * pad, cs + 2 * pad), 1)

    def draw_graph(self, rect, key, label):
        pygame.draw.rect(self.screen, PANEL2, rect, border_radius=4)
        vals = self.sim.hist[key]
        col = GRAPH_COLS[key]
        cur = vals[-1] if vals else 0
        # values live in a right-hand gutter, OUTSIDE the plot area, so
        # text never sits on top of the curve
        gut = self.fonts.size("00000.0")[0] + 10
        gx = rect.right - gut + 4
        self.text("%s" % label, rect.x + 6, rect.y + 4, col, self.fonts)
        self.text("%s" % _fmt(cur), gx, rect.y + 4, INK, self.fonts)
        if len(vals) >= 2:
            lo = min(vals); hi = max(vals)
            span = (hi - lo) or 1.0
            x0 = rect.x + 6; x1 = rect.right - gut - 4
            y0 = rect.y + 20; y1 = rect.bottom - 6
            W = x1 - x0
            # pixel-sample the RAW series to fit the width (display only,
            # values themselves are never smoothed)
            n = len(vals)
            if n > W:
                idx = np.linspace(0, n - 1, int(W)).astype(int)
                series = [vals[k] for k in idx]
            else:
                series = vals
            pts = []
            for k, v in enumerate(series):
                px = x0 + (k / (len(series) - 1)) * W
                py = y1 - (v - lo) / span * (y1 - y0)
                pts.append((px, py))
            if len(pts) >= 2:
                pygame.draw.lines(self.screen, col, False, pts, 1)
            if rect.h >= 48:
                self.text("%s" % _fmt(hi), gx, rect.y + 20, INK_DIM, self.fonts)
                self.text("%s" % _fmt(lo), gx, rect.bottom - 16, INK_DIM, self.fonts)

    def button(self, rect, label, cb, on=False):
        b = Button(rect, label, cb, on)
        self._buttons.append(b)
        mx, my = pygame.mouse.get_pos()
        b.hot = b.rect.collidepoint(mx, my)
        color = BTN_ON if on else (BTN_HOT if b.hot else BTN)
        pygame.draw.rect(self.screen, color, b.rect, border_radius=4)
        tw = self.fonts.size(label)[0]
        self.text(label, b.rect.centerx - tw // 2, b.rect.y + 5, INK, self.fonts)

    def draw_panel(self):
        p = self.panel_rect
        pygame.draw.rect(self.screen, PANEL, p, border_radius=6)
        x = p.x + 12; y = p.y + 10
        s = self.sim

        # header / clock
        self.text("TIDEPOOL", x, y, ACCENT, self.fontb)
        self.text("open-ended evolution -- no authored goals", x, y + 22, INK_DIM, self.fonts)
        y += 44
        tick_s = ("tick %d/%d" % (s.tick, s.p.end_tick)) if s.p.end_tick > 0 \
            else ("tick %d" % s.tick)
        clock = "%s   pop %d   %s   x%d" % (
            tick_s, s.population, "PAUSED" if self.paused else "run",
            self.speeds[self.speed_i])
        self.text(clock, x, y, INK); y += 20
        mem = "MEMORY_ENABLED: %s" % ("ON" if self.memory_enabled else "OFF")
        self.text(mem, x, y, GOOD if self.memory_enabled else WARN); y += 18
        self.text("mean energy %6.1f   fps %2d" % (
            (s.energy.mean() if s.population else 0.0), int(self.clock.get_fps())),
            x, y, INK_DIM, self.fonts); y += 22

        # control buttons row 1
        self._buttons = []
        bw = (p.w - 24 - 3 * 6) // 4
        bh = 24
        bx = x
        self.button((bx, y, bw, bh), "Pause" if not self.paused else "Resume", self.toggle_pause)
        self.button((bx + (bw + 6), y, bw, bh), "Slower [", self.slower)
        self.button((bx + 2 * (bw + 6), y, bw, bh), "Faster ]", self.faster)
        self.button((bx + 3 * (bw + 6), y, bw, bh), "Memory", self.toggle_memory,
                    on=self.memory_enabled)
        y += bh + 6
        self.button((bx, y, bw, bh), "Export", self.do_export)
        self.button((bx + (bw + 6), y, bw, bh), "Reset", self.do_reset)
        self.text("(uses params below)", bx + 2 * (bw + 6), y + 4,
                  INK_DIM, self.fonts)
        y += bh + 12

        # graphs -- height flexes to the space remaining above the parameter
        # block, so panel sections never collide at small window sizes
        n_rows = (len(self.param_defs) + 1) // 2
        below = 18 + n_rows * 22 + 6 + 34 + 48   # params, legend, status area
        gh = max(30, min(96, (p.bottom - y - below) // 4 - 6))
        gw = p.w - 24
        for key, label in (("population", "population"),
                           ("clusters", "behavioral clusters"),
                           ("deposits", "persistent deposits (cells)"),
                           ("shelters", "distinct sheltered regions")):
            self.draw_graph(pygame.Rect(x, y, gw, gh), key, label)
            y += gh + 6
        y += 4

        # parameter panel
        self.text("PARAMETERS (apply on Reset)", x, y, ACCENT, self.fonts); y += 18
        colw = (p.w - 24) // 2
        for col in range(2):
            defs = self.param_defs[col::2]
            px = x + col * colw
            py = y
            for (label, attr, step, lo, hi, fmt) in defs:
                val = getattr(self.pending, attr)
                self.button((px, py, 18, 18), "-",
                            lambda a=attr, s=-step, l=lo, h=hi, f=fmt: self.bump_param(a, s, l, h, f))
                self.button((px + colw - 30, py, 18, 18), "+",
                            lambda a=attr, s=step, l=lo, h=hi, f=fmt: self.bump_param(a, s, l, h, f))
                self.text("%s" % label, px + 22, py + 2, INK_DIM, self.fonts)
                vtxt = "off" if (attr == "end_tick" and val == 0) else fmt.format(val)
                vw = self.fonts.size(vtxt)[0]
                self.text(vtxt, px + colw - 34 - vw, py + 2, INK, self.fonts)
                py += 22
        y = py + 6

        # legend + status (long status wraps to two lines instead of
        # overflowing the panel; the second line replaces the hint)
        y = self._legend(x, y)
        fit = max((p.w - 24) // max(self.fonts.size("M")[0], 1), 8)
        if len(self.status) <= fit:
            self.text(self.status, x, p.bottom - 40, INK_DIM, self.fonts)
            self.text("click a pixel to inspect an agent", x, p.bottom - 22,
                      INK_DIM, self.fonts)
        else:
            self.text(self.status[:fit], x, p.bottom - 40, INK_DIM, self.fonts)
            self.text(self.status[fit:2 * fit], x, p.bottom - 22,
                      INK_DIM, self.fonts)

        # inspector (overlay near bottom of grid if an agent is selected)
        self.draw_inspector()

    def _legend(self, x, y):
        """Color key. Wraps onto extra rows instead of running off the
        panel edge. Returns the y just below the last row."""
        items = [((40, 150, 40), "land food"), ((40, 60, 200), "water/fish"),
                 ((170, 40, 40), "RAISE dep"), ((150, 150, 30), "LOWER dep"),
                 ((90, 90, 150), "shelter")]
        right = self.panel_rect.right - 12
        cx, cy = x, y
        for col, name in items:
            w = 15 + self.fonts.size(name)[0] + 12
            if cx + w > right and cx > x:
                cx = x
                cy += 16
            pygame.draw.rect(self.screen, col, (cx, cy, 12, 12))
            self.text(name, cx + 15, cy - 1, INK_DIM, self.fonts)
            cx += w
        return cy + 20

    def draw_inspector(self):
        if self.selected_id is None:
            return
        info = self.sim.agent_info(self.selected_id)
        bw = min(300, self.grid_rect.w - 16)
        box = pygame.Rect(self.grid_rect.x + 8, self.grid_rect.bottom - 172, bw, 164)
        s = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
        s.fill((0, 0, 0, 185))
        self.screen.blit(s, box.topleft)
        pygame.draw.rect(self.screen, (90, 90, 110), box, 1)
        x = box.x + 8; y = box.y + 6
        if info is None:
            self.text("agent %d has died" % self.selected_id, x, y, WARN, self.fonts)
            return
        o = info["outputs"]
        lines = [
            ("agent %d   lineage %d" % (info["id"], info["lineage"]), ACCENT),
            ("energy %.1f   pos %s" % (info["energy"], info["pos"]), INK),
            ("on_water %s   sheltered %s" % (info["on_water"], info["sheltered"]), INK_DIM),
            ("-- memory inputs %s --" % ("(live)" if self.memory_enabled else "(zeroed)"), INK_DIM),
            ("  vec->food  (%+.2f, %+.2f)" % info["mem_vec_food"], INK),
            ("  vec->loss  (%+.2f, %+.2f)" % info["mem_vec_loss"], INK),
            ("  harmed flag %.2f" % info["mem_harmed"], INK),
            ("-- neural outputs --", INK_DIM),
            ("  move (%+.2f,%+.2f) consume %+.2f" % (o["move_x"], o["move_y"], o["consume"]), INK),
            ("  repro %+.2f dep_op %+.2f type %+.2f" % (o["reproduce"], o["deposit_op"], o["deposit_type"]), INK),
        ]
        for txt, col in lines:
            self.text(txt, x, y, col, self.fonts); y += 15

    # --------------------------------------------------------------- loop
    def run(self):
        self.running = True
        self._buttons = []
        while self.running:
            for e in pygame.event.get():
                self.handle_event(e)
            if not self.paused:
                self._advance(self.speeds[self.speed_i])
            self._layout()
            self.screen.fill(BG)
            self.draw_grid()
            self.draw_panel()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


def _fmt(v):
    if isinstance(v, float):
        if abs(v) >= 1000: return "%.0f" % v
        if abs(v) >= 10:   return "%.1f" % v
        return "%.2f" % v
    return str(v)


if __name__ == "__main__":
    App().run()
