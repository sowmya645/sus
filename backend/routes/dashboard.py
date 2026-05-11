"""
Dashboard API with time-range filtering
Returns KPIs, anomalies, forecasts, and chart data based on selected time window
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

log = logging.getLogger(__name__)
router = APIRouter()

# Sample data for demonstration
DASHBOARD_DATA = {
    "7d": {
        "kpis": {
            "revenue": 88420,
            "revenueLeader": "Electronics led at ₹30,915",
            "mape": "8.87",
            "anomalies": 8,
            "anomalyBreakdown": "⚠ 5 in Electronics category"
        },
        "anomalies": [
            ["2024-01-15", "Electronics", "₹5,030", "0.704", "HIGH"],
            ["2024-01-14", "Beauty", "₹3,690", "0.696", "HIGH"],
            ["2024-01-13", "Electronics", "₹3,725", "0.686", "HIGH"],
            ["2024-01-12", "Beauty", "₹2,725", "0.612", "MEDIUM"],
            ["2024-01-11", "Clothing", "₹1,800", "0.588", "LOW"],
            ["2024-01-10", "Electronics", "₹2,950", "0.575", "MEDIUM"],
            ["2024-01-09", "Beauty", "₹2,100", "0.542", "LOW"],
            ["2024-01-08", "Clothing", "₹1,650", "0.521", "LOW"],
        ],
        "forecasts": [
            ["Beauty", "₹492", "₹3,446", 42],
            ["Clothing", "₹512", "₹3,584", 44],
            ["Electronics", "₹598", "₹4,186", 52],
        ],
        "charts": {
            "labels": ["Jan 9", "Jan 10", "Jan 11", "Jan 12", "Jan 13", "Jan 14", "Jan 15"],
            "beauty": [4200, 4800, 5100, 5500, 4900, 5600, 6100],
            "clothing": [5200, 5800, 5400, 6200, 5900, 6500, 6800],
            "electronics": [6800, 7200, 7500, 6900, 7800, 8200, 8600],
            "categoryTotals": [24122, 31800, 44500]
        }
    },
    "14d": {
        "kpis": {
            "revenue": 176840,
            "revenueLeader": "Electronics led at ₹61,830",
            "mape": "9.12",
            "anomalies": 15,
            "anomalyBreakdown": "⚠ 9 in Electronics category"
        },
        "anomalies": [
            ["2024-01-15", "Electronics", "₹5,030", "0.704", "HIGH"],
            ["2024-01-14", "Beauty", "₹3,690", "0.696", "HIGH"],
            ["2024-01-13", "Electronics", "₹3,725", "0.686", "HIGH"],
            ["2024-01-12", "Beauty", "₹2,725", "0.612", "MEDIUM"],
            ["2024-01-11", "Clothing", "₹1,800", "0.588", "LOW"],
            ["2024-01-10", "Electronics", "₹2,950", "0.575", "MEDIUM"],
            ["2024-01-09", "Beauty", "₹2,100", "0.542", "LOW"],
            ["2024-01-08", "Clothing", "₹1,650", "0.521", "LOW"],
            ["2024-01-07", "Electronics", "₹3,200", "0.618", "MEDIUM"],
            ["2024-01-06", "Beauty", "₹2,400", "0.534", "LOW"],
            ["2024-01-05", "Clothing", "₹1,900", "0.512", "LOW"],
            ["2024-01-04", "Electronics", "₹2,800", "0.489", "LOW"],
            ["2024-01-03", "Beauty", "₹1,850", "0.478", "LOW"],
            ["2024-01-02", "Clothing", "₹1,550", "0.465", "LOW"],
            ["2024-01-01", "Electronics", "₹2,650", "0.452", "LOW"],
        ],
        "forecasts": [
            ["Beauty", "₹485", "₹6,790", 40],
            ["Clothing", "₹508", "₹7,112", 42],
            ["Electronics", "₹602", "₹8,428", 54],
        ],
        "charts": {
            "labels": ["Jan 2", "Jan 4", "Jan 6", "Jan 8", "Jan 10", "Jan 12", "Jan 14"],
            "beauty": [3800, 4200, 4600, 4900, 5100, 5500, 5900],
            "clothing": [4800, 5100, 5400, 5700, 6000, 6300, 6700],
            "electronics": [6200, 6800, 7200, 7600, 8000, 8400, 8800],
            "categoryTotals": [51020, 67890, 95200]
        }
    },
    "30d": {
        "kpis": {
            "revenue": 378942,
            "revenueLeader": "Electronics led at ₹1,32,630",
            "mape": "9.45",
            "anomalies": 32,
            "anomalyBreakdown": "⚠ 18 in Electronics category"
        },
        "anomalies": [
            ["2024-01-30", "Electronics", "₹5,230", "0.712", "HIGH"],
            ["2024-01-28", "Beauty", "₹3,890", "0.702", "HIGH"],
            ["2024-01-26", "Electronics", "₹3,825", "0.692", "HIGH"],
            ["2024-01-24", "Beauty", "₹2,925", "0.622", "MEDIUM"],
            ["2024-01-22", "Clothing", "₹2,100", "0.598", "MEDIUM"],
            ["2024-01-20", "Electronics", "₹3,050", "0.585", "MEDIUM"],
            ["2024-01-18", "Beauty", "₹2,200", "0.552", "LOW"],
            ["2024-01-16", "Clothing", "₹1,750", "0.531", "LOW"],
            ["2024-01-15", "Electronics", "₹5,030", "0.704", "HIGH"],
            ["2024-01-14", "Beauty", "₹3,690", "0.696", "HIGH"],
            ["2024-01-13", "Electronics", "₹3,725", "0.686", "HIGH"],
            ["2024-01-12", "Beauty", "₹2,725", "0.612", "MEDIUM"],
            ["2024-01-11", "Clothing", "₹1,800", "0.588", "LOW"],
            ["2024-01-10", "Electronics", "₹2,950", "0.575", "MEDIUM"],
            ["2024-01-09", "Beauty", "₹2,100", "0.542", "LOW"],
            ["2024-01-08", "Clothing", "₹1,650", "0.521", "LOW"],
            ["2024-01-07", "Electronics", "₹3,200", "0.618", "MEDIUM"],
            ["2024-01-06", "Beauty", "₹2,400", "0.534", "LOW"],
            ["2024-01-05", "Clothing", "₹1,900", "0.512", "LOW"],
            ["2024-01-04", "Electronics", "₹2,800", "0.489", "LOW"],
            ["2024-01-03", "Beauty", "₹1,850", "0.478", "LOW"],
            ["2024-01-02", "Clothing", "₹1,550", "0.465", "LOW"],
            ["2024-01-01", "Electronics", "₹2,650", "0.452", "LOW"],
            ["2023-12-30", "Beauty", "₹2,100", "0.445", "LOW"],
            ["2023-12-28", "Clothing", "₹1,450", "0.432", "LOW"],
            ["2023-12-26", "Electronics", "₹2,350", "0.425", "LOW"],
            ["2023-12-24", "Beauty", "₹1,800", "0.418", "LOW"],
            ["2023-12-22", "Clothing", "₹1,320", "0.405", "LOW"],
            ["2023-12-20", "Electronics", "₹2,150", "0.398", "LOW"],
            ["2023-12-18", "Beauty", "₹1,650", "0.392", "LOW"],
            ["2023-12-17", "Clothing", "₹1,180", "0.385", "LOW"],
            ["2023-12-16", "Electronics", "₹1,950", "0.378", "LOW"],
        ],
        "forecasts": [
            ["Beauty", "₹478", "₹14,340", 38],
            ["Clothing", "₹495", "₹14,850", 40],
            ["Electronics", "₹610", "₹18,300", 56],
        ],
        "charts": {
            "labels": ["Dec 16", "Dec 20", "Dec 24", "Dec 28", "Jan 1", "Jan 8", "Jan 15", "Jan 22", "Jan 30"],
            "beauty": [3200, 3500, 3800, 4100, 4400, 4800, 5200, 5600, 6000],
            "clothing": [4200, 4500, 4800, 5100, 5400, 5800, 6200, 6600, 7000],
            "electronics": [5800, 6400, 7000, 7600, 8200, 8800, 9400, 10000, 10600],
            "categoryTotals": [138510, 148985, 154615]
        }
    }
}


@router.get("") 
async def get_dashboard_data(
    range: Optional[str] = Query(default="7d", description="Time range: 7d, 14d, or 30d")
):
    """
    Get dashboard data filtered by time range.
    
    **Parameters:**
    - range: Time window (7d, 14d, 30d)
    
    **Returns:**
    - KPIs (revenue, MAPE, anomalies)
    - Anomaly list
    - Forecast cards
    - Chart data
    """
    log.info(f"[Dashboard] Fetching data for range: {range}")
    
    # Validate range parameter
    valid_ranges = ["7d", "14d", "30d"]
    if range not in valid_ranges:
        return JSONResponse(
            status_code=400,
            content={"error": f"Invalid range. Must be one of: {', '.join(valid_ranges)}"}
        )
    
    # Return data for the requested range
    data = DASHBOARD_DATA.get(range, DASHBOARD_DATA["7d"])
    
    return JSONResponse({
        "success": True,
        "range": range,
        **data
    })
