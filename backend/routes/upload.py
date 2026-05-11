"""
upload.py
─────────
File upload endpoint for custom dataset forecasting.
Supports CSV, Excel, JSON with ML forecasting (Prophet, ARIMA, XGBoost).
"""

import logging
import io
import json
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse, StreamingResponse
import pandas as pd
import numpy as np
from pydantic import BaseModel

# ML imports
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    STATS_AVAILABLE = True
except ImportError:
    STATS_AVAILABLE = False

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

log = logging.getLogger(__name__)
router = APIRouter()

# ── Request/Response Models ───────────────────────────────────────────────────

class ForecastRequest(BaseModel):
    date_column: str
    target_column: str
    forecast_horizon: int = 7
    model_type: str = "prophet"  # prophet, arima, xgboost
    confidence_interval: float = 0.95


class ForecastResponse(BaseModel):
    success: bool
    message: str
    forecast_data: List[Dict[str, Any]]
    model_type: str
    metrics: Dict[str, float]
    insights: List[str]
    download_url: Optional[str] = None


# ── File Parsing ──────────────────────────────────────────────────────────────

def parse_uploaded_file(file: UploadFile) -> pd.DataFrame:
    """Parse CSV, Excel, or JSON files into DataFrame."""
    content = file.file.read()
    filename = file.filename.lower()
    
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        elif filename.endswith('.json'):
            df = pd.read_json(io.StringIO(content.decode('utf-8')))
        else:
            raise HTTPException(400, f"Unsupported file format: {filename}")
        
        # Basic validation
        if df.empty:
            raise HTTPException(400, "File is empty")
        
        if len(df) < 10:
            raise HTTPException(400, "Dataset too small (minimum 10 rows required)")
        
        log.info(f"[Upload] Parsed {len(df)} rows, {len(df.columns)} columns from {file.filename}")
        return df
        
    except Exception as e:
        log.error(f"[Upload] Parse error: {e}")
        raise HTTPException(400, f"Failed to parse file: {str(e)}")


def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """Auto-detect date column."""
    date_keywords = ['date', 'time', 'day', 'timestamp', 'period', 'month', 'year']
    
    for col in df.columns:
        col_lower = col.lower()
        # Check for date keywords
        if any(kw in col_lower for kw in date_keywords):
            try:
                pd.to_datetime(df[col])
                return col
            except:
                continue
    
    # Try all columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                pd.to_datetime(df[col])
                return col
            except:
                continue
    
    return None


def detect_target_column(df: pd.DataFrame, date_col: str) -> Optional[str]:
    """Auto-detect target/numeric column for forecasting."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude obvious ID columns
    exclude_patterns = ['id', 'index', 'code', 'sku', 'product_id']
    
    for col in numeric_cols:
        col_lower = col.lower()
        if any(pat in col_lower for pat in exclude_patterns):
            continue
        # Prefer columns with keywords like sales, revenue, demand, quantity
        target_keywords = ['sales', 'revenue', 'demand', 'quantity', 'amount', 'price', 'value', 'units', 'count']
        if any(kw in col_lower for kw in target_keywords):
            return col
    
    # Return first numeric column if no keyword match
    for col in numeric_cols:
        col_lower = col.lower()
        if not any(pat in col_lower for pat in exclude_patterns):
            return col
    
    return numeric_cols[0] if numeric_cols else None


# ── ML Forecasting Models ─────────────────────────────────────────────────────

def run_prophet_forecast(
    df: pd.DataFrame, 
    date_col: str, 
    target_col: str, 
    horizon: int,
    confidence: float
) -> Dict[str, Any]:
    """Run Prophet forecasting model."""
    
    if not PROPHET_AVAILABLE:
        raise HTTPException(500, "Prophet not installed. Run: pip install prophet")
    
    try:
        # Prepare data for Prophet
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
        
        # Remove outliers and missing values
        prophet_df = prophet_df.dropna()
        prophet_df = prophet_df[prophet_df['y'] > 0]
        
        if len(prophet_df) < 10:
            raise ValueError("Not enough valid data points after cleaning")
        
        # Fit Prophet model with error handling for stan_backend
        try:
            model = Prophet(
                interval_width=confidence,
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False
            )
            model.fit(prophet_df)
        except AttributeError as ae:
            if "stan_backend" in str(ae):
                log.error("[Prophet] Stan backend not initialized. Try: pip install cmdstanpy")
                raise HTTPException(500, "Prophet backend not properly initialized. Please use XGBoost or ARIMA model instead, or reinstall Prophet: pip install prophet cmdstanpy")
            raise
        
        # Generate future dates
        future = model.make_future_dataframe(periods=horizon)
        forecast = model.predict(future)
        
        # Extract results
        last_date = prophet_df['ds'].max()
        future_forecast = forecast[forecast['ds'] > last_date].copy()
        
        results = []
        for _, row in future_forecast.iterrows():
            results.append({
                'date': row['ds'].strftime('%Y-%m-%d'),
                'forecast': round(row['yhat'], 2),
                'lower_bound': round(row['yhat_lower'], 2),
                'upper_bound': round(row['yhat_upper'], 2),
            })
        
        # Calculate metrics
        train_size = int(len(prophet_df) * 0.8)
        train_df = prophet_df.iloc[:train_size]
        test_df = prophet_df.iloc[train_size:]
        
        test_model = Prophet()
        test_model.fit(train_df)
        test_future = test_model.make_future_dataframe(periods=len(test_df))
        test_forecast = test_model.predict(test_future)
        
        # Align predictions and actuals safely by merging on ds
        test_merged = test_df.merge(
            test_forecast[['ds', 'yhat']], on='ds', how='inner'
        )
        if len(test_merged) < 2:
            # Fallback: use last N rows of forecast aligned by position
            n = min(len(test_df), len(test_forecast) - train_size)
            predictions = test_forecast.iloc[-n:]['yhat'].values
            actuals = test_df.iloc[-n:]['y'].values
        else:
            predictions = test_merged['yhat'].values
            actuals = test_merged['y'].values

        mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
        rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
        
        # Generate insights
        insights = []
        trend = float(forecast['trend'].iloc[-1]) - float(forecast['trend'].iloc[-horizon-1])
        if trend > 0:
            insights.append(f"📈 Upward trend detected. Expected growth: {trend:.1f} units over next {horizon} days")
        else:
            insights.append(f"📉 Downward trend detected. Expected decline: {abs(trend):.1f} units over next {horizon} days")
        
        avg_forecast = float(np.mean([r['forecast'] for r in results]))
        insights.append(f"💰 Average forecasted value: ₹{avg_forecast:,.2f}")
        
        # Detect seasonality
        weekly = float(forecast['weekly'].std())
        if weekly > 0.1 * float(forecast['yhat'].mean()):
            insights.append("📅 Strong weekly seasonality detected")
        
        return {
            'forecast_data': results,
            'metrics': {'mape': float(round(mape, 2)), 'rmse': float(round(rmse, 2))},
            'insights': insights,
            'model_type': 'prophet'
        }
        
    except Exception as e:
        log.error(f"[Prophet] Forecast error: {e}")
        raise HTTPException(500, f"Prophet forecasting failed: {str(e)}")


def run_arima_forecast(
    df: pd.DataFrame, 
    date_col: str, 
    target_col: str, 
    horizon: int
) -> Dict[str, Any]:
    """Run ARIMA forecasting model."""
    
    if not STATS_AVAILABLE:
        raise HTTPException(500, "Statsmodels not installed. Run: pip install statsmodels")
    
    try:
        # Prepare time series
        ts_df = df[[date_col, target_col]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col])
        ts_df = ts_df.set_index(date_col)
        ts_df = ts_df[target_col].resample('D').mean().fillna(method='ffill')
        
        if len(ts_df) < 20:
            raise ValueError("Need at least 20 data points for ARIMA")
        
        # Fit ARIMA (auto-select order)
        model = ARIMA(ts_df, order=(5, 1, 0))
        fitted = model.fit()
        
        # Generate forecast
        forecast_result = fitted.get_forecast(steps=horizon)
        forecast_mean = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int()
        
        # Build results
        results = []
        last_date = ts_df.index[-1]
        for i in range(horizon):
            forecast_date = last_date + timedelta(days=i+1)
            results.append({
                'date': forecast_date.strftime('%Y-%m-%d'),
                'forecast': round(forecast_mean.iloc[i], 2),
                'lower_bound': round(conf_int.iloc[i, 0], 2),
                'upper_bound': round(conf_int.iloc[i, 1], 2),
            })
        
        # Metrics - convert numpy types to Python floats
        mape = float(np.mean(np.abs(fitted.resid / ts_df)) * 100)
        rmse = float(np.sqrt(np.mean(fitted.resid ** 2)))
        
        insights = [
            f"📊 ARIMA(5,1,0) model fitted with AIC: {float(fitted.aic):.1f}",
            f"💰 Average forecast: ₹{float(np.mean(forecast_mean)):,.2f}",
        ]
        
        if float(forecast_mean.iloc[-1]) > float(forecast_mean.iloc[0]):
            insights.append("📈 Forecast shows increasing trend")
        else:
            insights.append("📉 Forecast shows decreasing trend")
        
        return {
            'forecast_data': results,
            'metrics': {'mape': float(round(mape, 2)), 'rmse': float(round(rmse, 2))},
            'insights': insights,
            'model_type': 'arima'
        }
        
    except Exception as e:
        log.error(f"[ARIMA] Forecast error: {e}")
        raise HTTPException(500, f"ARIMA forecasting failed: {str(e)}")


def run_xgboost_forecast(
    df: pd.DataFrame, 
    date_col: str, 
    target_col: str, 
    horizon: int
) -> Dict[str, Any]:
    """Run XGBoost-based forecasting with feature engineering."""
    
    try:
        import xgboost as xgb
    except ImportError:
        raise HTTPException(500, "XGBoost not installed")
    
    try:
        # Feature engineering
        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        
        # Create time-based features
        df_copy['dayofweek'] = df_copy[date_col].dt.dayofweek
        df_copy['month'] = df_copy[date_col].dt.month
        df_copy['day'] = df_copy[date_col].dt.day
        df_copy['quarter'] = df_copy[date_col].dt.quarter
        df_copy['year'] = df_copy[date_col].dt.year
        df_copy['is_weekend'] = (df_copy['dayofweek'] >= 5).astype(int)
        
        # Lag features
        df_copy['lag_1'] = df_copy[target_col].shift(1)
        df_copy['lag_7'] = df_copy[target_col].shift(7)
        df_copy['rolling_mean_7'] = df_copy[target_col].shift(1).rolling(7).mean()
        
        # Drop rows with NaN from lag features
        df_copy = df_copy.dropna()
        
        feature_cols = ['dayofweek', 'month', 'day', 'quarter', 'year', 'is_weekend', 
                       'lag_1', 'lag_7', 'rolling_mean_7']
        
        X = df_copy[feature_cols]
        y = df_copy[target_col]
        
        # Train model
        model = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)
        model.fit(X, y)
        
        # Generate future predictions
        last_date = df_copy[date_col].max()
        results = []
        
        # Use last known values for iterative forecasting
        last_row = df_copy.iloc[-1].copy()
        
        for i in range(horizon):
            future_date = last_date + timedelta(days=i+1)
            
            # Create feature row
            features = {
                'dayofweek': future_date.dayofweek,
                'month': future_date.month,
                'day': future_date.day,
                'quarter': (future_date.month-1)//3 + 1,
                'year': future_date.year,
                'is_weekend': 1 if future_date.dayofweek >= 5 else 0,
                'lag_1': last_row[target_col],
                'lag_7': last_row.get('lag_1', last_row[target_col]),
                'rolling_mean_7': last_row.get('rolling_mean_7', last_row[target_col])
            }
            
            X_pred = pd.DataFrame([features])
            forecast_val = float(model.predict(X_pred)[0])  # Convert numpy float32 to Python float
            
            results.append({
                'date': future_date.strftime('%Y-%m-%d'),
                'forecast': round(forecast_val, 2),
                'lower_bound': round(forecast_val * 0.9, 2),
                'upper_bound': round(forecast_val * 1.1, 2),
            })
            
            # Update for next iteration
            last_row['lag_7'] = last_row.get('lag_1', last_row[target_col])
            last_row['lag_1'] = forecast_val
            last_row[target_col] = forecast_val
        
        # Metrics on training data
        predictions = model.predict(X)
        mape = float(np.mean(np.abs((y - predictions) / y)) * 100)  # Convert to Python float
        rmse = float(np.sqrt(np.mean((y - predictions) ** 2)))  # Convert to Python float
        
        # Feature importance insights
        importance = {k: float(v) for k, v in zip(feature_cols, model.feature_importances_)}  # Convert to Python floats
        top_feature = max(importance, key=importance.get)
        
        avg_forecast = float(np.mean([r['forecast'] for r in results]))  # Convert to Python float
        
        insights = [
            f"🎯 Top predictive feature: {top_feature}",
            f"💰 Average forecast: ₹{avg_forecast:,.2f}",
            f"📊 Model trained on {len(df_copy)} records"
        ]
        
        if results[-1]['forecast'] > results[0]['forecast']:
            insights.append("📈 Forecast trend: Increasing")
        elif results[-1]['forecast'] < results[0]['forecast']:
            insights.append("📉 Forecast trend: Decreasing")
        
        return {
            'forecast_data': results,
            'metrics': {'mape': float(round(mape, 2)), 'rmse': float(round(rmse, 2))},
            'insights': insights,
            'model_type': 'xgboost'
        }
        
    except Exception as e:
        log.error(f"[XGBoost] Forecast error: {e}")
        raise HTTPException(500, f"XGBoost forecasting failed: {str(e)}")


# ── API Endpoints ─────────────────────────────────────────────────────────────

@router.post("/", summary="Upload dataset and generate forecast")
async def upload_and_forecast(
    file: UploadFile = File(..., description="CSV, Excel, or JSON file"),
    date_column: Optional[str] = Form(None, description="Date column name (auto-detected if not provided)"),
    target_column: Optional[str] = Form(None, description="Target column to forecast (auto-detected if not provided)"),
    forecast_horizon: int = Form(7, description="Number of days to forecast (default: 7)"),
    model_type: str = Form("prophet", description="Model: prophet, arima, xgboost"),
    confidence_interval: float = Form(0.95, description="Confidence interval (default: 0.95)"),
):
    """
    Upload a dataset file and generate ML-powered forecasts.
    
    **Supported formats:** CSV, Excel (.xlsx, .xls), JSON
    
    **Models:**
    - `prophet`: Facebook Prophet (best for seasonality)
    - `arima`: Auto-regressive model (best for trends)
    - `xgboost`: Gradient boosting (best for complex patterns)
    
    **Response includes:**
    - Forecasted values with confidence intervals
    - Model performance metrics (MAPE, RMSE)
    - AI-generated insights
    """
    
    log.info(f"[Upload] Received: {file.filename}, model={model_type}, horizon={forecast_horizon}")
    
    # Validate file
    allowed_extensions = {'.csv', '.xlsx', '.xls', '.json'}
    file_ext = '.' + file.filename.split('.')[-1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(400, f"Invalid file format. Allowed: {allowed_extensions}")
    
    # Parse file
    df = parse_uploaded_file(file)
    
    # Auto-detect columns if not provided
    if date_column is None:
        date_column = detect_date_column(df)
        if date_column is None:
            raise HTTPException(400, "Could not auto-detect date column. Please specify.")
        log.info(f"[Upload] Auto-detected date column: {date_column}")
    
    if target_column is None:
        target_column = detect_target_column(df, date_column)
        if target_column is None:
            raise HTTPException(400, "Could not auto-detect target column. Please specify.")
        log.info(f"[Upload] Auto-detected target column: {target_column}")
    
    # Validate columns exist
    if date_column not in df.columns:
        raise HTTPException(400, f"Date column '{date_column}' not found")
    if target_column not in df.columns:
        raise HTTPException(400, f"Target column '{target_column}' not found")
    
    # Run forecasting with fallback
    try:
        if model_type == "prophet":
            try:
                result = run_prophet_forecast(df, date_column, target_column, forecast_horizon, confidence_interval)
            except HTTPException as he:
                # If Prophet fails due to backend issue, fallback to XGBoost
                if "stan_backend" in str(he.detail) or "backend not properly initialized" in str(he.detail):
                    log.warning(f"[Upload] Prophet failed, falling back to XGBoost: {he.detail}")
                    result = run_xgboost_forecast(df, date_column, target_column, forecast_horizon)
                    result['fallback_from'] = 'prophet'
                    result['fallback_reason'] = 'Prophet backend not initialized'
                else:
                    raise
        elif model_type == "arima":
            result = run_arima_forecast(df, date_column, target_column, forecast_horizon)
        elif model_type == "xgboost":
            result = run_xgboost_forecast(df, date_column, target_column, forecast_horizon)
        else:
            raise HTTPException(400, f"Unknown model type: {model_type}")
        
        # Build response message
        message = f"Forecast generated using {result.get('model_type', model_type).upper()} model"
        if 'fallback_from' in result:
            message += f" (fallback from {result['fallback_from']}: {result['fallback_reason']})"
        
        return JSONResponse({
            "success": True,
            "message": message,
            **result
        })
        
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"[Upload] Forecasting error: {e}")
        raise HTTPException(500, f"Forecasting failed: {str(e)}")


@router.post("/preview", summary="Preview uploaded file structure")
async def preview_file(file: UploadFile = File(...)):
    """Preview first 10 rows and detected columns of uploaded file."""
    
    df = parse_uploaded_file(file)
    
    # Detect columns
    date_col = detect_date_column(df)
    target_col = detect_target_column(df, date_col) if date_col else None
    
    # Get sample data
    preview = df.head(10).to_dict(orient='records')
    
    # Column info
    columns = []
    for col in df.columns:
        col_info = {
            'name': col,
            'type': str(df[col].dtype),
            'sample': str(df[col].iloc[0]) if len(df) > 0 else None
        }
        columns.append(col_info)
    
    return JSONResponse({
        "filename": file.filename,
        "rows": len(df),
        "columns": columns,
        "detected_date_column": date_col,
        "detected_target_column": target_col,
        "preview": preview
    })


@router.get("/download/{forecast_id}", summary="Download forecast results as CSV")
async def download_forecast(forecast_id: str):
    """Download forecast results as CSV file."""
    # This would typically fetch from cache/database
    # For now, return a placeholder
    raise HTTPException(501, "Download endpoint - implement caching first")


@router.get("/models", summary="List available forecasting models")
async def list_models():
    """Get list of available ML models and their status."""
    models = []
    
    models.append({
        "id": "prophet",
        "name": "Facebook Prophet",
        "description": "Best for seasonal data and trend analysis. Handles missing data and outliers well.",
        "available": PROPHET_AVAILABLE,
        "best_for": ["Seasonal data", "Daily/weekly patterns", "Holiday effects"]
    })
    
    models.append({
        "id": "arima",
        "name": "ARIMA",
        "description": "Auto-regressive model best for trend analysis and stationary time series.",
        "available": STATS_AVAILABLE,
        "best_for": ["Trend analysis", "Stationary data", "Short-term forecasts"]
    })
    
    models.append({
        "id": "xgboost",
        "name": "XGBoost",
        "description": "Gradient boosting with feature engineering. Best for complex non-linear patterns.",
        "available": True,
        "best_for": ["Complex patterns", "Multiple features", "High accuracy"]
    })
    
    return {"models": models}