# AQ-GPT: Delhi-NCR Air Quality Analysis Assistant

AI-powered air quality analysis tool for the Delhi-NCR region. Combines ground sensor data, satellite observations, meteorology, and LLM-based reasoning to answer questions about air pollution.

## Screenshots

| Landing Page | Current Conditions |
|:---:|:---:|
| ![Landing](docs/landing.png) | ![Current Conditions](docs/current_conditions.png) |

| Source Attribution | Satellite Data |
|:---:|:---:|
| ![Attribution](docs/attribution.png) | ![Satellite](docs/satellite.png) |

| Health Advisory |
|:---:|
| ![Health](docs/health.png) |

## Features

- Real-time AQ conditions with AQI cards and trend sparklines
- Source attribution (traffic, industry, dust, biomass, power plants)
- Satellite data visualization (TROPOMI NO2, MODIS AOD, VIIRS fires)
- Wind transport analysis with upwind source identification
- Health advisories with activity-specific guidance
- What-if intervention analysis with before/after heatmaps
- Power plant mapping on satellite imagery

## Setup

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or pip

### Install

```bash
# Clone the repo
git clone https://github.com/nipunbatra/aq-gpt.git
cd aq-gpt

# Install dependencies
uv sync
```

### Set up Gemini API key (optional)

The app works without an API key using template-based responses. For LLM-powered analysis, get a free key from [Google AI Studio](https://aistudio.google.com/apikey) and either:

**Option A** — export in your shell:

```bash
export GEMINI_API_KEY="your-key-here"
```

**Option B** — create a `.env` file in the project root:

```
GEMINI_API_KEY=your-key-here
```

> `.env` is already in `.gitignore` so your key won't be committed.

### Run

```bash
uv run streamlit run aqgpt/app.py
```

The app opens at [http://localhost:8501](http://localhost:8501).

## Usage

1. Pick a question from the sidebar categories or type your own
2. Adjust location (lat/lon), radius, pollutant, and time window in Settings
3. View the LLM analysis + interactive visualizations
4. Expand "Evidence" at the bottom to see which tool calls were made

## Project Structure

```
aqgpt/
  app.py              # Streamlit UI and visualizations
  llm.py              # Gemini LLM wrapper with tool context
  prompts/system.txt  # System prompt for the LLM
  tools/
    aq.py             # Air quality data (ground stations)
    met.py            # Meteorology (wind, BLH, temperature)
    sources.py        # Pollution sources (roads, industry, kilns, power plants)
    attribution.py    # Source attribution model
    satellite.py      # Satellite data (TROPOMI, MODIS, VIIRS)
  data/               # Mock datasets (parquet + geojson)
```

## Data

The app ships with mock data for Delhi-NCR (Jan 2025). Data files in `aqgpt/data/` include:

- **Ground stations**: 15 CPCB/DPCC monitoring stations with hourly PM2.5, PM10, NO2, SO2, O3, CO
- **Meteorology**: Wind speed/direction, temperature, humidity, boundary layer height
- **Sources**: Roads, industrial clusters, brick kilns, power plants, construction sites
- **Satellite**: Simulated TROPOMI NO2 columns, MODIS AOD, VIIRS fire detections
