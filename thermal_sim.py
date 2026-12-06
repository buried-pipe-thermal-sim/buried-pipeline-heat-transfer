import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class BuriedPipeThermalModel:
    """
    1D radial/soil-coupled heat transfer model for a buried pipeline
    under steady or periodic surface temperature variations.
    """

    def __init__(
        self,
        pipe_radius: float = 0.25,          # m
        burial_depth: float = 1.50,         # m (centerline depth)
        soil_conductivity: float = 1.4,     # W/(m·K)
        soil_density: float = 1800.0,       # kg/m^3
        soil_specific_heat: float = 1000.0, # J/(kg·K)
        fluid_temp: float = 65.0,           # °C
        convection_coeff: float = 150.0,    # W/(m^2·K)
        ambient_soil_temp: float = 15.0,    # °C
    ):
        self.r_p = pipe_radius
        self.depth = burial_depth
        self.k_soil = soil_conductivity
        self.rho_soil = soil_density
        self.cp_soil = soil_specific_heat
        self.t_fluid = fluid_temp
        self.h_conv = convection_coeff
        self.t_amb = ambient_soil_temp

    def _effective_thermal_resistance(self) -> float:
        """
        Approximates conduction thermal resistance per unit length (m·K/W)
        for a buried cylinder using depth-to-radius ratio.
        """
        ratio = max(self.depth / self.r_p, 1.05)
        shape_factor = 2.0 * np.pi / np.arccosh(ratio)
        r_cond = 1.0 / (self.k_soil * shape_factor)
        r_conv = 1.0 / (2.0 * np.pi * self.r_p * self.h_conv)
        return r_cond + r_conv

    def simulate(self, hours: float = 240.0, steps: int = 240) -> dict:
        """
        Simulates pipe wall/effective temperature evolution over time (in hours).
        """
        t_span = (0.0, hours * 3600.0)
        t_eval = np.linspace(t_span[0], t_span[1], steps)

        # Effective thermal capacitance per meter of pipe/surrounding zone (J/(m·K))
        shell_thickness = 0.35
        shell_area = np.pi * ((self.r_p + shell_thickness) ** 2 - self.r_p ** 2)
        c_eff = max(self.rho_soil * self.cp_soil * shell_area, 1e4)
        r_eff = self._effective_thermal_resistance()

        def ode(_t, temp):
            # Heat gain from fluid minus heat loss toward surrounding soil
            q_in = (self.t_fluid - temp[0]) / r_eff
            q_out = (temp[0] - self.t_amb) / (r_eff * 1.5)
            return [(q_in - q_out) / c_eff]

        sol = solve_ivp(
            ode,
            t_span=t_span,
            y0=[self.t_amb],
            t_eval=t_eval,
            method="RK45",
        )

        time_hours = sol.t / 3600.0
        temp_c = sol.y[0]
        heat_loss_w_per_m = (temp_c - self.t_amb) / (r_eff * 1.5)

        return {
            "time_hours": time_hours,
            "temperature_c": temp_c,
            "heat_loss_w_per_m": heat_loss_w_per_m,
            "steady_state_temp_c": float(temp_c[-1]),
            "steady_state_heat_loss_w_per_m": float(heat_loss_w_per_m[-1]),
        }

    def plot_results(self, results: dict, output_path: str = "thermal_profile.png") -> None:
        time_h = results["time_hours"]
        temp_c = results["temperature_c"]
        heat_loss = results["heat_loss_w_per_m"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

        ax1.plot(time_h, temp_c, linewidth=2)
        ax1.set_ylabel("Temperature (°C)")
        ax1.set_title("Buried Pipeline Thermal Transient Response")
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2.plot(time_h, heat_loss, linewidth=2)
        ax2.set_xlabel("Time (hours)")
        ax2.set_ylabel("Heat Loss (W/m)")
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    model = BuriedPipeThermalModel(
        pipe_radius=0.25,
        burial_depth=1.5,
        soil_conductivity=1.4,
        fluid_temp=65.0,
        ambient_soil_temp=15.0,
    )
    res = model.simulate(hours=240, steps=240)
    print(f"Final Temperature: {res['steady_state_temp_c']:.2f} °C")
    print(f"Final Heat Loss: {res['steady_state_heat_loss_w_per_m']:.2f} W/m")
    model.plot_results(res)
