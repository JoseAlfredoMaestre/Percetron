import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------- Clase Perceptrón ----------
class Perceptron:
    def __init__(self, n_inputs, n_outputs=1, weights=None, threshold=None, learning_rate=0.1):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.weights = np.random.uniform(-0.5, 0.5, (n_outputs, n_inputs)) if weights is None else np.array(weights)
        self.threshold = np.random.uniform(-0.5, 0.5, n_outputs) if threshold is None else np.array(threshold)
        self.learning_rate = learning_rate

    def activation_step(self, x):
        return np.where(x >= 0.0, 1.0, 0.0)

    def net_input(self, X):
        return np.dot(X, self.weights.T) - self.threshold

    def predict(self, X):
        X = np.atleast_2d(X).astype(float)
        net = self.net_input(X)
        return self.activation_step(net)

    def train_delta(self, X, Y, max_iters=1000, max_error=0.0, progress_callback=None):
        X = np.array(X, dtype=float)
        Y = np.array(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        errors_history = []
        for it in range(1, max_iters + 1):
            total_error = 0.0
            for p in range(X.shape[0]):
                xp = X[p]
                yp = Y[p]
                yp_hat = self.predict(xp).reshape(-1)
                e = yp - yp_hat
                self.weights += (self.learning_rate * e).reshape(-1, 1) * xp.reshape(1, -1)
                self.threshold -= self.learning_rate * e
                total_error += np.sum(np.abs(e))

            error_promedio = total_error / (X.shape[0] * self.n_outputs)
            errors_history.append(error_promedio)

            if progress_callback:
                progress_callback(it, error_promedio)

            if error_promedio <= max_error:
                break

        return errors_history


# ---------- Interfaz Streamlit ----------
st.set_page_config(page_title="Perceptrón Simple", layout="wide")
st.title("🧠 Perceptrón Simple - Simulación Interactiva")
st.sidebar.header("📂 Cargar Dataset")
file = st.sidebar.file_uploader("Sube un CSV, JSON o Excel", type=["csv", "json", "xlsx", "xls"])

if file:
    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.name.endswith(".json"):
            df = pd.read_json(file)
        else:
            df = pd.read_excel(file)
        st.success(f"Dataset cargado: {len(df)} patrones.")
        st.dataframe(df)

    except Exception as e:
        st.error(f"No se pudo cargar el dataset: {e}")
        st.stop()

    # Detectar entradas y salidas
    cols = list(df.columns)
    output_cols = [cols[-1]]
    input_cols = [c for c in cols if c not in output_cols]

    # --- Configuración de parámetros ---
    st.sidebar.markdown("### 🔧 Configuración de parámetros")
    learning_rate = st.sidebar.slider("Tasa de aprendizaje (η)", 0.01, 1.0, 0.1, 0.01)
    max_iters = st.sidebar.number_input("Iteraciones máximas", min_value=1, value=200)
    max_error = st.sidebar.number_input("Error máximo permitido", min_value=0.0, value=0.0)

    # Crear perceptrón
    if "perceptron" not in st.session_state:
        st.session_state.perceptron = Perceptron(len(input_cols), len(output_cols), learning_rate=learning_rate)

    st.sidebar.markdown("### ▶️ Entrenamiento")
    if st.sidebar.button("Entrenar"):
        st.session_state.perceptron = Perceptron(len(input_cols), len(output_cols), learning_rate=learning_rate)
        X = df[input_cols].values
        Y = df[output_cols].values

        progress_bar = st.progress(0)
        status_text = st.empty()
        chart = st.line_chart([])

        def progress_callback(it, error):
            progress_bar.progress(min(it / max_iters, 1.0))
            status_text.text(f"Iteración: {it} | Error: {error:.4f}")
            chart.add_rows({"Error": [error]})

        errors = st.session_state.perceptron.train_delta(
            X, Y, max_iters=max_iters, max_error=max_error, progress_callback=progress_callback
        )

        st.success(f"Entrenamiento finalizado. Error final: {errors[-1]:.4f}")
        st.write("Pesos finales:")
        st.write(st.session_state.perceptron.weights)
        st.write("Umbrales finales:")
        st.write(st.session_state.perceptron.threshold)

    # --- Probar patrones (SIEMPRE DISPONIBLE) ---
    st.subheader("🔍 Probar Patrones")
    idx = st.number_input("Selecciona índice del dataset", min_value=0, max_value=len(df)-1, value=0)
    if st.button("Probar patrón del dataset"):
        if "perceptron" in st.session_state:
            x = df.iloc[idx][input_cols].values
            y_true = df.iloc[idx][output_cols].values
            y_pred = st.session_state.perceptron.predict(x)
            color = "🟢" if y_pred[0] == 1 else "🔴"
            st.info(f"{color} Entrada: {x}\nSalida esperada: {y_true}\nSalida calculada: {y_pred}")
        else:
            st.warning("Primero entrena el perceptrón antes de probar patrones.")

    st.subheader("🆕 Probar patrón nuevo")
    user_input = st.text_input(f"Ingrese {len(input_cols)} valores separados por coma (ej: 0,1)")
    if st.button("Probar nuevo patrón"):
        if "perceptron" in st.session_state:
            try:
                x_new = np.array([float(v.strip()) for v in user_input.split(",")])
                y_pred = st.session_state.perceptron.predict(x_new)
                color = "🟢" if y_pred[0] == 1 else "🔴"
                st.success(f"{color} Entrada: {x_new}\nSalida calculada: {y_pred}")
            except:
                st.error("Por favor ingrese valores válidos.")
        else:
            st.warning("Primero entrena el perceptrón antes de probar patrones.")

else:
    st.info("Sube un dataset para comenzar.")


