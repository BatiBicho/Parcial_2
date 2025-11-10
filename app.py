import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configurar la página
st.set_page_config(
    page_title="Predictor de Cancelaciones Hotel",
    page_icon="🏨",
    layout="centered"
)

# Título principal
st.title("Predictor de Cancelaciones")
st.markdown("Ingresa los datos básicos de la reserva para predecir si será cancelada")

# Cargar el modelo y preprocesadores
@st.cache_resource
def cargar_modelos():
    try:
        modelo = joblib.load('k_nn_optimizado_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return modelo, scaler
    except:
        st.error("❌ No se pudieron cargar los modelos.")
        return None, None

modelo, scaler = cargar_modelos()

if modelo and scaler:
    
    # Solo las características MÁS IMPORTANTES
    st.subheader("Información de la Reserva")
    
    col1, col2 = st.columns(2)
    
    with col1:
        hotel = st.selectbox("Tipo de Hotel", ["City Hotel", "Resort Hotel"])
        lead_time = st.slider("Días de Antelación", 0, 365, 30, 
                             help="Cuántos días antes se hizo la reserva")
        adultos = st.number_input("Número de Adultos", 1, 10, 2)
        precio = st.number_input("Precio por Noche ($)", 0, 500, 100)
        
    with col2:
        tipo_deposito = st.selectbox("Tipo de Depósito", 
                                   ["Sin Depósito", "No Reembolsable", "Reembolsable"])
        solicitudes = st.number_input("Solicitudes Especiales", 0, 5, 0,
                                    help="Como cama extra, dieta especial, etc.")
        cliente_repetido = st.radio("¿Cliente Repetido?", ["No", "Sí"])
        cambios_reserva = st.number_input("Cambios en la Reserva", 0, 10, 0)
    
    # NUEVO: Input del mes
    st.subheader("Fecha de Llegada")
    col_fecha1, col_fecha2 = st.columns(2)
    
    with col_fecha1:
        mes_llegada = st.selectbox("Mes de Llegada", [
            "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
            "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"
        ])
    
    with col_fecha2:
        año_llegada = st.selectbox("Año de Llegada", [2015, 2016, 2017])
    
    # Botón para predecir
    if st.button("Predecir Probabilidad de Cancelación", type="primary", use_container_width=True):
        
        try:
            # Mapear mes a número
            meses_a_numeros = {
                "Enero": 0, "Febrero": 1, "Marzo": 2, "Abril": 3,
                "Mayo": 4, "Junio": 5, "Julio": 6, "Agosto": 7,
                "Septiembre": 8, "Octubre": 9, "Noviembre": 10, "Diciembre": 11
            }
            
            # Valores por defecto para características faltantes (basados en promedios del dataset)
            datos_default = {
                'hotel': 1 if hotel == "Resort Hotel" else 0,
                'lead_time': lead_time,
                'arrival_date_year': año_llegada,  # Usar el año seleccionado
                'arrival_date_month': meses_a_numeros[mes_llegada],  # Usar el mes seleccionado
                'arrival_date_week_number': 27,  # Semana promedio
                'arrival_date_day_of_month': 15,  # Día promedio del mes
                'stays_in_weekend_nights': 0,
                'stays_in_week_nights': 3,
                'adults': adultos,
                'children': 0,
                'babies': 0,
                'meal': 1,  # BB (desayuno)
                'country': 150,  # País común
                'market_segment': 2,  # Online TA
                'distribution_channel': 2,  # TA/TO
                'is_repeated_guest': 1 if cliente_repetido == "Sí" else 0,
                'previous_cancellations': 0,
                'previous_bookings_not_canceled': 0,
                'reserved_room_type': 3,  # Tipo común
                'assigned_room_type': 3,  # Tipo común
                'booking_changes': cambios_reserva,
                'deposit_type': 0 if tipo_deposito == "Sin Depósito" else 1 if tipo_deposito == "No Reembolsable" else 2,
                'agent': 240,  # Agente común
                'days_in_waiting_list': 0,
                'customer_type': 1,  # Transient
                'adr': precio,
                'required_car_parking_spaces': 0,
                'total_of_special_requests': solicitudes
            }
            
            # Crear DataFrame
            datos_usuario = pd.DataFrame([datos_default])
            
            # Escalar y predecir
            datos_escalados = scaler.transform(datos_usuario)
            prediccion = modelo.predict(datos_escalados)[0]
            probabilidad = modelo.predict_proba(datos_escalados)[0]
            
            # Mostrar resultados de forma visual
            st.markdown("---")
            st.subheader("Resultado de la Predicción")
            
            # Barra de probabilidad visual
            prob_cancelar = probabilidad[1]
            
            col_res1, col_res2 = st.columns([2, 1])
            
            with col_res1:
                # Barra de progreso visual
                st.markdown(f"**Probabilidad de Cancelación:** {prob_cancelar:.1%}")
                st.progress(float(prob_cancelar))
                
                # Interpretación del riesgo
                if prob_cancelar < 0.3:
                    st.success("**BAJO RIESGO** - La reserva probablemente se mantendrá")
                elif prob_cancelar < 0.7:
                    st.warning("**RIESGO MODERADO** - Monitorear esta reserva")
                else:
                    st.error("**ALTO RIESGO** - Alta probabilidad de cancelación")
            
            with col_res2:
                # Métricas rápidas
                st.metric(
                    label="Decisión del Modelo", 
                    value="CANCELARÁ" if prediccion == 1 else "NO CANCELARÁ",
                    delta=f"{prob_cancelar:.1%} prob."
                )
            
            # Información adicional sobre temporada
            st.markdown("---")
            st.subheader("💡 Análisis de Temporada")
            
            # Mostrar información sobre el mes seleccionado
            meses_alta_temporada = ["Julio", "Agosto", "Diciembre", "Enero"]
            meses_media_temporada = ["Abril", "Mayo", "Junio", "Septiembre", "Octubre"]
            
            if mes_llegada in meses_alta_temporada:
                st.info(f"**📅 {mes_llegada} es temporada alta** - Mayor ocupación hotelera")
            elif mes_llegada in meses_media_temporada:
                st.info(f"**📅 {mes_llegada} es temporada media** - Ocupación moderada")
            else:
                st.info(f"**📅 {mes_llegada} es temporada baja** - Menor ocupación hotelera")
            
                
        except Exception as e:
            st.error(f"Error en la predicción: {e}")

else:
    st.warning("""
    **Configuración requerida:**
    
    1. Ejecuta primero el entrenamiento del modelo
    2. Asegúrate de tener en la misma carpeta:
       - `mejor_modelo.pkl`
       - `scaler.pkl`
    """)

# Información adicional
st.markdown("---")
with st.expander("Acerca de este predictor"):
    st.markdown("""
    **Características que considera el modelo:**
    - **Tiempo de antelación**: Reservas muy anticipadas tienen más riesgo
    - **Tipo de depósito**: Depósitos no reembolsables reducen cancelaciones
    - **Cliente repetido**: Clientes frecuentes son más confiables
    - **Precio y solicitudes**: Indicadores del compromiso del cliente
    - **Temporada**: Mes y año de llegada afectan probabilidades
    - **Solicitudes especiales**: Clientes que especifican preferencias están más involucrados
    
    **Precisión del modelo:** +80% en pruebas internas
    """)