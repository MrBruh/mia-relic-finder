"""
3D Target Finder - Locate targets using seeker distance feedback.

Seeker feedback levels:
  none   -> target is more than 150 blocks away
  far    -> target is 100-150 blocks away
  medium -> target is 50-100 blocks away
  close  -> target is 25-50 blocks away
  near   -> target is 0-25 blocks away
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox, RadioButtons

SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readings.json")

FEEDBACK_RANGES = {
    "none":   (150, 500),
    "far":    (100, 150),
    "medium": (50, 100),
    "close":  (25, 50),
    "near":   (0, 25),
}

NUM_PARTICLES = 50_000
SEARCH_RADIUS = 500  # initial search space half-width


class TargetFinder:
    def __init__(self):
        self.readings = []       # list of (x, y, z, min_dist, max_dist)
        self.particles = None    # Nx3 array of candidate positions
        self.reset_particles()
        self._load_readings()
        self.setup_ui()

    def reset_particles(self):
        """Seed particles uniformly in a sphere around origin."""
        # Generate uniform points in a sphere using rejection-free method
        directions = np.random.normal(0, 1, size=(NUM_PARTICLES, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        radii = SEARCH_RADIUS * np.cbrt(np.random.uniform(0, 1, NUM_PARTICLES))
        self.particles = directions * radii[:, np.newaxis]

    def add_reading(self, x, y, z, feedback):
        """Add a seeker reading and filter particles."""
        min_dist, max_dist = FEEDBACK_RANGES[feedback]
        self.readings.append((x, y, z, min_dist, max_dist))
        self._apply_filter(x, y, z, min_dist, max_dist)

    def _apply_filter(self, x, y, z, min_dist, max_dist):
        """Keep only particles consistent with this reading."""
        pos = np.array([x, y, z])
        dists = np.linalg.norm(self.particles - pos, axis=1)
        mask = (dists >= min_dist) & (dists <= max_dist)
        self.particles = self.particles[mask]

        # If particles get too sparse, resample around survivors
        if len(self.particles) < 500 and len(self.particles) > 0:
            self._resample()

    def _resample(self):
        """Resample particles around surviving ones to maintain density."""
        n = len(self.particles)
        if n == 0:
            return
        # Pick random survivors and jitter them
        indices = np.random.randint(0, n, size=NUM_PARTICLES)
        jitter_scale = max(5, self._spread() * 0.1)
        noise = np.random.normal(0, jitter_scale, size=(NUM_PARTICLES, 3))
        self.particles = self.particles[indices] + noise

        # Re-apply all past readings to keep consistency
        for x, y, z, mn, mx in self.readings:
            pos = np.array([x, y, z])
            dists = np.linalg.norm(self.particles - pos, axis=1)
            mask = (dists >= mn) & (dists <= mx)
            self.particles = self.particles[mask]
            if len(self.particles) == 0:
                break

    def _spread(self):
        """Measure how spread out the particles are."""
        if len(self.particles) == 0:
            return 0
        return np.mean(np.std(self.particles, axis=0))

    def estimate(self):
        """Return the centroid estimate and spread."""
        if len(self.particles) == 0:
            return None, None
        center = np.mean(self.particles, axis=0)
        spread = np.std(self.particles, axis=0)
        return center, spread

    # ── Persistence ─────────────────────────────────────────────────

    def _save_readings(self):
        """Save current readings to JSON file."""
        data = [{"x": x, "y": y, "z": z, "min": mn, "max": mx}
                for x, y, z, mn, mx in self.readings]
        with open(SAVE_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def _load_readings(self):
        """Load readings from JSON file and rebuild particles."""
        if not os.path.exists(SAVE_FILE):
            return
        try:
            with open(SAVE_FILE, "r") as f:
                data = json.load(f)
            self.readings = [(r["x"], r["y"], r["z"], r["min"], r["max"])
                             for r in data]
            if self.readings:
                self._rebuild_particles()
        except (json.JSONDecodeError, KeyError):
            pass  # ignore corrupt file

    # ── UI ──────────────────────────────────────────────────────────

    def setup_ui(self):
        self.fig = plt.figure(figsize=(14, 9))
        self.fig.patch.set_facecolor("#1a1a2e")

        # 3D plot takes the left portion
        self.ax = self.fig.add_axes([0.05, 0.15, 0.6, 0.8], projection="3d")
        self._style_axes()

        # Info text area
        self.info_ax = self.fig.add_axes([0.68, 0.55, 0.3, 0.35])
        self.info_ax.set_axis_off()
        self.info_text = self.info_ax.text(
            0, 1, "No readings yet.\nEnter coordinates and feedback.",
            transform=self.info_ax.transAxes, fontsize=10,
            verticalalignment="top", fontfamily="monospace",
            color="#e0e0e0",
        )

        # Input widgets
        def make_textbox(ax, initial="0"):
            ax.set_facecolor("#16213e")
            tb = TextBox(ax, "", initial=initial)
            tb.text_disp.set_color("#000000")
            return tb

        self.fig.text(0.69, 0.48, "X:", color="#e0e0e0", fontsize=10)
        ax_x = self.fig.add_axes([0.72, 0.47, 0.1, 0.04])
        self.tb_x = make_textbox(ax_x)

        self.fig.text(0.83, 0.48, "Y:", color="#e0e0e0", fontsize=10)
        ax_y = self.fig.add_axes([0.86, 0.47, 0.1, 0.04])
        self.tb_y = make_textbox(ax_y)

        self.fig.text(0.69, 0.42, "Z:", color="#e0e0e0", fontsize=10)
        ax_z = self.fig.add_axes([0.72, 0.41, 0.1, 0.04])
        self.tb_z = make_textbox(ax_z)

        # Feedback radio buttons
        ax_radio = self.fig.add_axes([0.69, 0.15, 0.12, 0.22])
        ax_radio.set_facecolor("#16213e")
        self.radio = RadioButtons(
            ax_radio, ["near", "close", "medium", "far", "none"],
            activecolor="#e94560",
        )
        for label in self.radio.labels:
            label.set_color("#e0e0e0")
            label.set_fontsize(10)

        # Buttons
        ax_add = self.fig.add_axes([0.84, 0.36, 0.12, 0.05])
        self.btn_add = Button(ax_add, "Add Reading",
                              color="#0f3460", hovercolor="#e94560")
        self.btn_add.label.set_color("#e0e0e0")
        self.btn_add.on_clicked(self._on_add)

        # Remove reading controls
        self.fig.text(0.84, 0.30, "Reading #:", color="#e0e0e0", fontsize=9)
        ax_rm_num = self.fig.add_axes([0.92, 0.285, 0.05, 0.04])
        self.tb_rm = make_textbox(ax_rm_num, initial="1")

        ax_remove = self.fig.add_axes([0.84, 0.23, 0.12, 0.05])
        self.btn_remove = Button(ax_remove, "Remove",
                                 color="#0f3460", hovercolor="#e94560")
        self.btn_remove.label.set_color("#e0e0e0")
        self.btn_remove.on_clicked(self._on_remove)

        ax_reset = self.fig.add_axes([0.84, 0.15, 0.12, 0.05])
        self.btn_reset = Button(ax_reset, "Reset",
                                color="#0f3460", hovercolor="#e94560")
        self.btn_reset.label.set_color("#e0e0e0")
        self.btn_reset.on_clicked(self._on_reset)

        self.fig.canvas.mpl_connect("close_event", self._on_close)

        self._draw_particles()
        plt.show()

    def _style_axes(self):
        self.ax.set_facecolor("#16213e")
        self.ax.set_xlabel("X", color="#e0e0e0")
        self.ax.set_ylabel("Z", color="#e0e0e0")
        self.ax.set_zlabel("Y", color="#e0e0e0")
        self.ax.tick_params(colors="#e0e0e0")
        self.ax.set_title("Target Finder", color="#e94560", fontsize=14, pad=10)
        for pane in [self.ax.xaxis.pane, self.ax.yaxis.pane, self.ax.zaxis.pane]:
            pane.set_facecolor("#16213e")
            pane.set_edgecolor("#0f3460")

    def _draw_particles(self):
        self.ax.cla()
        self._style_axes()

        # Draw reading positions
        if self.readings:
            rx = [r[0] for r in self.readings]
            ry = [r[1] for r in self.readings]
            rz = [r[2] for r in self.readings]
            self.ax.scatter(rx, rz, ry, c="#00ff88", marker="^", s=60,
                            label="Your positions", depthshade=False, zorder=5)

        n = len(self.particles)
        if n == 0:
            feedback_names = {v: k for k, v in FEEDBACK_RANGES.items()}
            reading_lines = ""
            for i, (rx, ry, rz, mn, mx) in enumerate(self.readings):
                name = feedback_names.get((mn, mx), "?")
                reading_lines += f"  #{i+1}: ({rx:.0f},{ry:.0f},{rz:.0f}) {name}\n"
            self._update_info(
                f"No valid candidates remain!\n"
                f"Try removing a reading or reset.\n"
                f"─────────────────────\n"
                f"Readings:\n{reading_lines}"
            )
            self.fig.canvas.draw_idle()
            return

        # Subsample for rendering performance
        max_draw = 5000
        if n > max_draw:
            idx = np.random.choice(n, max_draw, replace=False)
            pts = self.particles[idx]
        else:
            pts = self.particles

        # Color by density (distance from centroid)
        center = np.mean(self.particles, axis=0)
        d = np.linalg.norm(pts - center, axis=1)
        d_norm = d / (d.max() + 1e-9)

        self.ax.scatter(
            pts[:, 0], pts[:, 2], pts[:, 1],
            c=d_norm, cmap="plasma", s=2, alpha=0.5, label=f"Candidates ({n})"
        )

        # Mark centroid estimate
        self.ax.scatter(center[0], center[2], center[1], c="#00ffff", marker="*", s=200,
                        label="Estimate", depthshade=False, zorder=10)

        self.ax.legend(loc="upper left", fontsize=8,
                       facecolor="#16213e", labelcolor="#e0e0e0")

        # Auto-scale with some padding (axes: X->X, Y->Z, Z->Y)
        spread = self._spread()
        if spread > 0:
            pad = max(50, spread * 3)
            self.ax.set_xlim([center[0] - pad, center[0] + pad])
            self.ax.set_ylim([center[2] - pad, center[2] + pad])
            self.ax.set_zlim([center[1] - pad, center[1] + pad])

        center_est, spread_est = self.estimate()

        # Build readings list for display
        feedback_names = {v: k for k, v in FEEDBACK_RANGES.items()}
        reading_lines = ""
        for i, (rx, ry, rz, mn, mx) in enumerate(self.readings):
            name = feedback_names.get((mn, mx), "?")
            reading_lines += f"  #{i+1}: ({rx:.0f},{ry:.0f},{rz:.0f}) {name}\n"

        self._update_info(
            f"Readings:    {len(self.readings)}\n"
            f"Candidates:  {n}\n"
            f"Spread:      {self._spread():.1f}\n"
            f"─────────────────────\n"
            f"Estimate:\n"
            f"  X: {center_est[0]:8.1f}  (±{spread_est[0]:.1f})\n"
            f"  Y: {center_est[1]:8.1f}  (±{spread_est[1]:.1f})\n"
            f"  Z: {center_est[2]:8.1f}  (±{spread_est[2]:.1f})\n"
            f"─────────────────────\n"
            f"Readings:\n{reading_lines}"
        )
        self.fig.canvas.draw_idle()

    def _on_close(self, event):
        self._save_readings()

    def _update_info(self, text):
        self.info_text.set_text(text)

    def _on_add(self, event):
        try:
            x = float(self.tb_x.text)
            y = float(self.tb_y.text)
            z = float(self.tb_z.text)
        except ValueError:
            self._update_info("Invalid coordinates!\nEnter numbers for X, Y, Z.")
            self.fig.canvas.draw_idle()
            return

        feedback = self.radio.value_selected
        self.add_reading(x, y, z, feedback)
        self._save_readings()

        # Re-center particle generation after first reading
        if len(self.readings) == 1:
            center = np.array([x, y, z])
            r = FEEDBACK_RANGES[feedback]
            radius = r[1]
            dirs = np.random.normal(0, 1, size=(NUM_PARTICLES, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            r_extra = radius * 1.2 * np.cbrt(np.random.uniform(0, 1, NUM_PARTICLES))
            extra = dirs * r_extra[:, np.newaxis] + center
            self.particles = np.vstack([self.particles, extra])
            # Re-apply filter
            for rx, ry, rz, mn, mx in self.readings:
                pos = np.array([rx, ry, rz])
                dists = np.linalg.norm(self.particles - pos, axis=1)
                mask = (dists >= mn) & (dists <= mx)
                self.particles = self.particles[mask]

        self._draw_particles()

    def _on_remove(self, event):
        try:
            idx = int(self.tb_rm.text) - 1  # 1-based to 0-based
        except ValueError:
            self._update_info("Invalid reading number!")
            self.fig.canvas.draw_idle()
            return
        if idx < 0 or idx >= len(self.readings):
            self._update_info(f"No reading #{idx + 1}. Have {len(self.readings)}.")
            self.fig.canvas.draw_idle()
            return
        self.readings.pop(idx)
        self._save_readings()
        self._rebuild_particles()
        self._draw_particles()

    def _rebuild_particles(self):
        """Reset particles and re-apply all current readings."""
        self.reset_particles()
        if self.readings:
            # Also spawn particles centered on the first reading
            x, y, z, mn, mx = self.readings[0]
            center = np.array([x, y, z])
            radius = mx
            dirs = np.random.normal(0, 1, size=(NUM_PARTICLES, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            r_extra = radius * 1.2 * np.cbrt(np.random.uniform(0, 1, NUM_PARTICLES))
            extra = dirs * r_extra[:, np.newaxis] + center
            self.particles = np.vstack([self.particles, extra])
            for rx, ry, rz, rmn, rmx in self.readings:
                pos = np.array([rx, ry, rz])
                dists = np.linalg.norm(self.particles - pos, axis=1)
                mask = (dists >= rmn) & (dists <= rmx)
                self.particles = self.particles[mask]
                if len(self.particles) == 0:
                    break

    def _on_reset(self, event):
        self.readings.clear()
        self._save_readings()
        self.reset_particles()
        self._draw_particles()


if __name__ == "__main__":
    TargetFinder()
