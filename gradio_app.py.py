import gradio as gr
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import datetime
import os
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. BACKEND: DATA LOADING, PREPROCESSING & MODEL TRAINING ---
def load_and_train_model():
    """
    Loads the dataset, preprocesses it, trains two models (Linear Regression & Random Forest),
    compares their performance, and returns the best model along with analytics data.
    """
    print("Status: Initializing System...")
    
    file_path = 'smart_meter_data.csv'
    if not os.path.exists(file_path):
        return None, None, None, None, None, "Error: Data file 'smart_meter_data.csv' not found."

    try:
        # Load Data
        df = pd.read_csv(file_path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df = df.set_index('Timestamp')
        
        # --- Anomaly Detection ---
        # Count abnormal instances in the last 30 days
        last_30_days_data = df.last('30D')
        anomaly_count = last_30_days_data[last_30_days_data['Anomaly_Label'] == 'Abnormal'].shape[0]
        
        # --- Monthly Aggregation (For Graphs) ---
        df_monthly = df['Electricity_Consumed'].resample('ME').sum().to_frame()
        avg_monthly_kwh = df_monthly['Electricity_Consumed'].mean()
        
        # --- Daily Aggregation (For Training) ---
        df_daily = df['Electricity_Consumed'].resample('D').sum().to_frame()
        df_daily['Temperature'] = df['Temperature'].resample('D').mean()
        df_daily['Humidity'] = df['Humidity'].resample('D').mean()
        df_daily['Wind_Speed'] = df['Wind_Speed'].resample('D').mean()
        
        # Feature Engineering
        df_daily['month'] = df_daily.index.month
        df_daily['day_of_week'] = df_daily.index.dayofweek
        df_daily['day_of_year'] = df_daily.index.dayofyear
        df_daily['consumption_yesterday'] = df_daily['Electricity_Consumed'].shift(1)
        
        # Drop NaN values created by shifting
        df_daily = df_daily.dropna()
        
        # Define Features and Target
        features = ['Temperature', 'Humidity', 'Wind_Speed', 'month', 'day_of_week', 'day_of_year', 'consumption_yesterday']
        target = 'Electricity_Consumed'
        
        # --- MODEL TRAINING & SELECTION ---
        print("Status: Training and Comparing Models...")
        X = df_daily[features]
        y = df_daily[target]
        
        # Split into Training and Testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Model 1: Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_preds = lr_model.predict(X_test)
        lr_mae = mean_absolute_error(y_test, lr_preds)
        
        # Model 2: Random Forest Regressor
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_preds = rf_model.predict(X_test)
        rf_mae = mean_absolute_error(y_test, rf_preds)
        
        print(f"   -> Linear Regression MAE: {lr_mae:.4f}")
        print(f"   -> Random Forest MAE:     {rf_mae:.4f}")
        
        # Select the Best Model (Lowest Error)
        if rf_mae < lr_mae:
            print("✅ Selected Model: Random Forest")
            final_model = rf_model
            final_model.fit(X, y) # Retrain on full dataset
        else:
            print("✅ Selected Model: Linear Regression")
            final_model = lr_model
            final_model.fit(X, y) # Retrain on full dataset
            
        return final_model, features, df_monthly, anomaly_count, avg_monthly_kwh, "Success"
        
    except Exception as e:
        return None, None, None, None, None, f"Error: {str(e)}"

# --- INITIALIZE SYSTEM ---
# This runs once when the app starts to prepare everything
model, features, df_monthly, anomaly_count, avg_monthly_kwh, status = load_and_train_model()

if status != "Success":
    print(f"Critical Error: {status}")
    exit()

# --- 2. PREDICTION LOGIC ---
def predict_energy_consumption(temp, humidity, wind_speed, consumption_yesterday, prediction_date, tariff_rate, savings_target):
    """
    Predicts consumption and bill based on user inputs and selected model.
    """
    try:
        pred_date = datetime.datetime.strptime(prediction_date, "%Y-%m-%d")
        
        input_data = {
            'Temperature': temp,
            'Humidity': humidity,
            'Wind_Speed': wind_speed,
            'month': pred_date.month,
            'day_of_week': pred_date.weekday(),
            'day_of_year': pred_date.timetuple().tm_yday,
            'consumption_yesterday': consumption_yesterday
        }
        
        input_df = pd.DataFrame([input_data], columns=features)
        
        # Predict
        predicted_kwh = model.predict(input_df)[0]
        predicted_bill = predicted_kwh * tariff_rate
        
        # Savings Calculation
        savings_html = ""
        if savings_target > 0:
            saved_amount = predicted_bill * (savings_target / 100)
            new_bill = predicted_bill - saved_amount
            savings_html = f"\n📉 Simulation: Saving {savings_target}% usage reduces bill to Rs. {new_bill:.2f} (You save Rs. {saved_amount:.2f})"
        
        return f"{predicted_kwh:.2f} KWH", f"Rs. {predicted_bill:.2f} {savings_html}"
    except Exception as e:
        return "Error", f"Details: {str(e)}"

# --- 3. VISUALIZATION LOGIC ---
def generate_dashboard_plots(tariff_rate):
    """
    Generates analytics charts for the dashboard using Seaborn.
    """
    # Use a clean, standard style for graphs
    sns.set_theme(style="whitegrid")
    
    # Plot 1: Monthly Consumption
    fig1 = plt.figure(figsize=(10, 5))
    sns.barplot(x=df_monthly.index, y=df_monthly['Electricity_Consumed'], color='skyblue')
    plt.title('Monthly Energy Consumption Trend')
    plt.ylabel('Total KWH')
    plt.xlabel('Month')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Plot 2: Monthly Bill Estimate
    # Recalculate historical bills based on the user's current tariff input
    df_monthly['Estimated_Bill'] = df_monthly['Electricity_Consumed'] * tariff_rate
    
    fig2 = plt.figure(figsize=(10, 5))
    sns.lineplot(x=df_monthly.index, y=df_monthly['Estimated_Bill'], marker='o', color='green', linewidth=2.5)
    plt.title(f'Estimated Monthly Bill Trend (Rate: Rs. {tariff_rate}/unit)')
    plt.ylabel('Cost (Rs)')
    plt.xlabel('Month')
    plt.grid(True, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Health Status Message
    if anomaly_count > 0:
        health_status = f"⚠️ ALERT: {anomaly_count} abnormal usage incidents detected in the last 30 days. Please check appliances."
    else:
        health_status = "✅ System Status: Normal. No abnormal usage detected recently."
        
    return fig1, fig2, health_status

# --- 4. INSIGHTS & COMPARISON LOGIC ---
def generate_insights(temp, humidity, current_bill_text, tariff_rate):
    """
    Provides smart recommendations and compares current bill with historical average.
    """
    # 1. Recommendations
    tips = []
    if temp > 30:
        tips.append("🔥 High Temperature: AC usage likely high. Set thermostat to 24°C to save ~6%.")
    elif temp < 15:
        tips.append("❄️ Low Temperature: Minimize electric heater usage. Insulate windows.")
    else:
        tips.append("🌤️ Mild Weather: Turn off HVAC systems and open windows.")
    
    if humidity > 70:
        tips.append("💧 High Humidity: Use the 'Dry Mode' on your Air Conditioner.")
        
    tips.append("💡 General: Turn off lights/fans in unoccupied rooms.")
    
    tips_str = "\n".join([f"• {tip}" for tip in tips])
    rec_text = f"### 💡 Smart Saving Tips:\n\n{tips_str}"
    
    # 2. Cost Comparison
    try:
        # Parse bill amount from the result string (e.g. "Rs. 450.00 ...")
        if "Rs." in current_bill_text:
            clean_bill = current_bill_text.split('Rs. ')[1].split(' ')[0]
            current_val = float(clean_bill)
        else:
            return rec_text, "Please predict a bill first."

        avg_bill = avg_monthly_kwh * tariff_rate
        diff = current_val - avg_bill
        percent_diff = (diff / avg_bill) * 100
        
        if diff > 0:
            comp_text = f"📈 Insight: Your estimated bill is **{percent_diff:.1f}% higher** than your historical average (Excess: Rs. {diff:.2f})."
        else:
            comp_text = f"📉 Insight: Good job! Your bill is **{abs(percent_diff):.1f}% lower** than average (Savings: Rs. {abs(diff):.2f})."
            
        return rec_text, f"### 💰 Cost Analysis\n\n**Historical Average:** Rs. {avg_bill:.2f}\n**Current Estimate:** Rs. {current_val:.2f}\n\n{comp_text}"
    except:
        return rec_text, "Please run a prediction in the 'Bill Predictor' tab first."

# --- 5. GRADIO UI CONSTRUCTION ---
# Using the standard 'Soft' theme as requested for a clean look
with gr.Blocks(title="Smart Energy Dashboard", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("# ⚡ Smart Energy AI Dashboard")
    
    with gr.Tabs():
        
        # TAB 1: PREDICTOR
        with gr.TabItem("🔮 Bill Predictor"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Predict Tomorrow's Bill")
                    # Inputs
                    temp = gr.Number(label="Average Temperature (°C)", value=25.0)
                    humidity = gr.Number(label="Average Humidity (%)", value=60.0)
                    wind_speed = gr.Number(label="Wind Speed (km/h)", value=10.0)
                    consumption_yesterday = gr.Number(label="Yesterday's Consumption (KWH)", value=50.0)
                    
                    tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
                    prediction_date = gr.Textbox(label="Prediction Date", value=tomorrow)
                    tariff_rate = gr.Number(label="Tariff Rate (Rs/Unit)", value=8.0)
                    
                    savings_target = gr.Slider(minimum=0, maximum=50, step=5, value=0, label="Simulate Savings Target (%)")
                    
                    predict_btn = gr.Button("Predict", variant="primary")
                
                with gr.Column():
                    gr.Markdown("### Prediction Results")
                    # Outputs
                    kwh_output = gr.Textbox(label="Predicted Consumption")
                    bill_output = gr.Textbox(label="Predicted Bill")
                    
            predict_btn.click(
                fn=predict_energy_consumption,
                inputs=[temp, humidity, wind_speed, consumption_yesterday, prediction_date, tariff_rate, savings_target],
                outputs=[kwh_output, bill_output]
            )

        # TAB 2: ANALYTICS DASHBOARD
        with gr.TabItem("📊 Analytics Dashboard"):
            gr.Markdown("### Historical Consumption & Cost Analysis")
            anomaly_status = gr.Textbox(label="System Health Status", value="Click Refresh to analyze...", interactive=False)
            refresh_btn = gr.Button("🔄 Refresh Graphs")
            
            plot1 = gr.Plot(label="Monthly Consumption Trend")
            plot2 = gr.Plot(label="Monthly Bill Estimation Trend")
            
            refresh_btn.click(
                fn=generate_dashboard_plots,
                inputs=[tariff_rate],
                outputs=[plot1, plot2, anomaly_status]
            )

        # TAB 3: INSIGHTS
        with gr.TabItem("💡 Insights & Recommendations"):
            gr.Markdown("### Personalized Recommendations")
            
            with gr.Row():
                with gr.Column():
                    get_tips_btn = gr.Button("Get Smart Tips", variant="secondary")
                    rec_output = gr.Markdown()
                
                with gr.Column():
                    comp_btn = gr.Button("Analyze Cost Efficiency", variant="secondary")
                    comp_output = gr.Markdown()
            
            # Link buttons to logic
            get_tips_btn.click(
                fn=generate_insights,
                inputs=[temp, humidity, bill_output, tariff_rate],
                outputs=[rec_output, comp_output]
            )
            
            comp_btn.click(
                fn=generate_insights,
                inputs=[temp, humidity, bill_output, tariff_rate],
                outputs=[rec_output, comp_output]
            )

# Launch the application
if __name__ == "__main__":
    app.launch(share=True)