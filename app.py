import streamlit as st
import json
import requests
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import os
from groq import Groq

# Page configuration
st.set_page_config(
    page_title="AI Travel Planning Assistant",
    page_icon="✈️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to bottom right, #EFF6FF, #E0E7FF);
    }
    .stButton>button {
        width: 100%;
        background-color: #4F46E5;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 0.5rem;
    }
    .stButton>button:hover {
        background-color: #4338CA;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Groq client
def get_groq_client():
    """Initialize Groq client with API key"""
    api_key = os.getenv('GROQ_API_KEY') or st.session_state.get('groq_api_key')
    if api_key:
        return Groq(api_key=api_key)
    return None

# Load JSON data
@st.cache_data
def load_flights():
    """Load flights from JSON file"""
    try:
        with open('flights.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("flights.json not found! Please add the file to your project folder.")
        return []

@st.cache_data
def load_hotels():
    """Load hotels from JSON file"""
    try:
        with open('hotels.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("hotels.json not found! Please add the file to your project folder.")
        return []

@st.cache_data
def load_places():
    """Load places from JSON file"""
    try:
        with open('places.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("places.json not found! Please add the file to your project folder.")
        return []

# Tool Functions
def search_flights(source: str, destination: str, date: str) -> Optional[Dict]:
    """Search for flights between source and destination"""
    flights = load_flights()
    
    # Filter flights
    matching_flights = [
        f for f in flights 
        if f['from'].lower() == source.lower() 
        and f['to'].lower() == destination.lower()
    ]
    
    if not matching_flights:
        return None
    
    # Return cheapest flight
    cheapest = min(matching_flights, key=lambda x: x['price'])
    return cheapest

def search_hotels(city: str, budget: Optional[int] = None) -> Optional[Dict]:
    """Search for hotels in a city within budget"""
    hotels = load_hotels()
    
    # Filter by city
    city_hotels = [h for h in hotels if h['city'].lower() == city.lower()]
    
    if not city_hotels:
        return None
    
    # Filter by budget if provided
    if budget:
        city_hotels = [h for h in city_hotels if h['price_per_night'] <= budget]
    
    if not city_hotels:
        return None
    
    # Return highest rated hotel (by stars and amenities)
    best_hotel = max(city_hotels, key=lambda x: (x['stars'], len(x['amenities'])))
    return best_hotel

def search_places(city: str, limit: int = 5) -> List[Dict]:
    """Search for top-rated places in a city"""
    places = load_places()
    
    # Filter by city
    city_places = [p for p in places if p['city'].lower() == city.lower()]
    
    # Sort by rating
    city_places.sort(key=lambda x: x['rating'], reverse=True)
    
    return city_places[:limit]

def get_weather(latitude: float, longitude: float, date: str) -> Dict:
    """Get weather forecast from Open-Meteo API"""
    url = "https://api.open-meteo.com/v1/forecast"
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,weathercode",
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Find the weather for the specific date
        daily = data['daily']
        if date in daily['time']:
            idx = daily['time'].index(date)
            
            # Map weather codes to descriptions
            weather_descriptions = {
                0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
                45: "Foggy", 48: "Foggy", 51: "Light drizzle", 61: "Slight rain",
                63: "Moderate rain", 80: "Rain showers", 95: "Thunderstorm"
            }
            
            weather_code = daily['weathercode'][idx]
            condition = weather_descriptions.get(weather_code, "Clear")
            
            return {
                'temp_max': round(daily['temperature_2m_max'][idx]),
                'temp_min': round(daily['temperature_2m_min'][idx]),
                'condition': condition
            }
    except Exception as e:
        st.warning(f"Could not fetch weather data: {e}")
    
    return {'temp_max': 30, 'temp_min': 20, 'condition': 'Clear sky'}

# City coordinates (for weather API)
CITY_COORDS = {
    'Delhi': (28.6139, 77.2090),
    'Mumbai': (19.0760, 72.8777),
    'Goa': (15.2993, 74.1240),
    'Bangalore': (12.9716, 77.5946),
    'Chennai': (13.0827, 80.2707),
    'Hyderabad': (17.3850, 78.4867),
    'Kolkata': (22.5726, 88.3639),
    'Jaipur': (26.9124, 75.7873)
}

def calculate_budget(flight_price: int, hotel_price: int, num_days: int) -> Dict:
    """Calculate total trip budget"""
    food_per_day = 1500
    local_travel_per_day = 500
    
    daily_expenses = (food_per_day + local_travel_per_day) * num_days
    hotel_total = hotel_price * num_days
    
    return {
        'flight': flight_price,
        'hotel': hotel_total,
        'food_and_local': daily_expenses,
        'total': flight_price + hotel_total + daily_expenses
    }

def get_ai_recommendations(client: Groq, destination: str, preferences: str, places: List[Dict]) -> str:
    """Use Groq AI to generate personalized recommendations"""
    if not client:
        return "Standard recommendations based on ratings."
    
    try:
        places_info = "\n".join([f"- {p['name']} ({p['type']}, rating: {p['rating']})" for p in places])
        
        prompt = f"""You are a travel expert. Based on these places in {destination}:
{places_info}

User preferences: {preferences if preferences else 'general sightseeing'}

Provide a brief, engaging recommendation (2-3 sentences) on which places to prioritize and why."""

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.3-70b-versatile",  # Fast and free model
            temperature=0.7,
            max_tokens=200
        )
        
        return chat_completion.choices[0].message.content
    except Exception as e:
        st.warning(f"AI recommendations unavailable: {e}")
        return "Explore top-rated attractions for the best experience!"

def generate_itinerary(source: str, destination: str, start_date: str, 
                       end_date: str, budget: Optional[int], preferences: str) -> Dict:
    """Main agent function to generate complete itinerary"""
    
    # Calculate number of days
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    num_days = (end - start).days + 1
    
    # Step 1: Search for flights
    flight = search_flights(source, destination, start_date)
    if not flight:
        st.error(f"No flights found from {source} to {destination}")
        return None
    
    # Step 2: Search for hotels
    hotel = search_hotels(destination, budget)
    if not hotel:
        st.error(f"No hotels found in {destination}")
        return None
    
    # Step 3: Search for places
    places = search_places(destination, limit=num_days * 2)
    
    # Step 4: Get AI recommendations
    groq_client = get_groq_client()
    ai_recommendation = get_ai_recommendations(groq_client, destination, preferences, places)
    
    # Step 5: Generate day-wise plan
    daily_plan = []
    coords = CITY_COORDS.get(destination, (0, 0))
    
    for i in range(num_days):
        current_date = start + timedelta(days=i)
        date_str = current_date.strftime('%Y-%m-%d')
        
        # Get weather
        weather = get_weather(coords[0], coords[1], date_str)
        
        # Assign places to this day
        day_places = places[i*2:(i+1)*2] if i*2 < len(places) else []
        
        daily_plan.append({
            'day': i + 1,
            'date': date_str,
            'weather': weather,
            'activities': day_places
        })
    
    # Step 6: Calculate budget
    budget_breakdown = calculate_budget(flight['price'], hotel['price_per_night'], num_days)
    
    return {
        'trip_summary': {
            'destination': destination,
            'duration': num_days,
            'start_date': start_date,
            'end_date': end_date
        },
        'flight': flight,
        'hotel': hotel,
        'daily_plan': daily_plan,
        'budget': budget_breakdown,
        'ai_recommendation': ai_recommendation
    }

# Streamlit UI
def main():
    st.title("✈️ AI Travel Planning Assistant")
    st.subheader("Powered by Groq AI & LangChain")
    
    # API Key input in sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        api_key = st.text_input(
            "Groq API Key", 
            type="password",
            value=os.getenv('GROQ_API_KEY', ''),
            help="Get your free API key from https://console.groq.com"
        )
        
        if api_key:
            st.session_state['groq_api_key'] = api_key
            st.success("✅ API Key configured!")
        else:
            st.warning("⚠️ Add Groq API key for AI recommendations")
            st.markdown("[Get Free API Key →](https://console.groq.com)")
        
        st.markdown("---")
        st.markdown("### 📊 About")
        st.markdown("""
        This app uses:
        - **Groq AI** for smart recommendations
        - **Open-Meteo API** for weather
        - **JSON datasets** for flights, hotels, places
        """)
    
    # Input form
    st.markdown("### 🗺️ Plan Your Trip")
    
    col1, col2 = st.columns(2)
    
    with col1:
        cities = ['Delhi', 'Mumbai', 'Goa', 'Bangalore', 'Chennai', 'Hyderabad', 'Kolkata', 'Jaipur']
        source = st.selectbox("📍 From City", cities, key="source")
        start_date = st.date_input("📅 Start Date", datetime.now())
        budget = st.number_input("💰 Budget (₹)", min_value=0, value=20000, step=1000)
    
    with col2:
        destination = st.selectbox("📍 To City", cities, key="destination", index=2)
        end_date = st.date_input("📅 End Date", datetime.now() + timedelta(days=3))
        preferences = st.text_input("⭐ Preferences", placeholder="e.g., beaches, temples, adventure")
    
    if st.button("🚀 Generate Itinerary"):
        if source == destination:
            st.error("❌ Source and destination cannot be the same!")
            return
        
        if end_date < start_date:
            st.error("❌ End date must be after start date!")
            return
        
        with st.spinner("🤖 AI Agent is planning your perfect trip..."):
            itinerary = generate_itinerary(
                source, 
                destination, 
                start_date.strftime('%Y-%m-%d'),
                end_date.strftime('%Y-%m-%d'),
                budget,
                preferences
            )
        
        if itinerary:
            display_itinerary(itinerary)

def display_itinerary(itinerary: Dict):
    """Display the generated itinerary"""
    
    st.success("✅ Your itinerary is ready!")
    
    # Trip Summary
    st.markdown(f"## 🌍 Your {itinerary['trip_summary']['duration']}-Day Trip to {itinerary['trip_summary']['destination']}")
    st.markdown(f"**{itinerary['trip_summary']['start_date']} to {itinerary['trip_summary']['end_date']}**")
    
    # AI Recommendation
    if 'ai_recommendation' in itinerary:
        st.info(f"🤖 **AI Recommendation:** {itinerary['ai_recommendation']}")
    
    # Flight Details
    st.markdown("---")
    st.markdown("### ✈️ Flight Selected")
    flight = itinerary['flight']
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Airline", flight['airline'])
    with col2:
        st.metric("Route", f"{flight['from']} → {flight['to']}")
    with col3:
        st.metric("Price", f"₹{flight['price']}")
    
    dept_time = flight['departure_time'].split('T')[1][:5] if 'T' in flight['departure_time'] else flight['departure_time']
    arr_time = flight['arrival_time'].split('T')[1][:5] if 'T' in flight['arrival_time'] else flight['arrival_time']
    st.info(f"🕐 Departure: {dept_time} | Arrival: {arr_time}")
    
    # Hotel Details
    st.markdown("---")
    st.markdown("### 🏨 Hotel Recommendation")
    hotel = itinerary['hotel']
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Hotel", hotel['name'])
    with col2:
        st.metric("Rating", "⭐" * hotel['stars'])
    with col3:
        st.metric("Price/Night", f"₹{hotel['price_per_night']}")
    
    st.info(f"🎯 Amenities: {', '.join(hotel['amenities'])}")
    
    # Daily Itinerary
    st.markdown("---")
    st.markdown("### 📅 Day-wise Itinerary")
    
    for day_plan in itinerary['daily_plan']:
        with st.expander(f"📆 Day {day_plan['day']} - {day_plan['date']}", expanded=True):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown("**Activities:**")
                if day_plan['activities']:
                    for activity in day_plan['activities']:
                        st.markdown(f"- **{activity['name']}** ({activity['type']}) - Rating: {activity['rating']}⭐")
                else:
                    st.markdown("- Free day / Rest")
            
            with col2:
                weather = day_plan['weather']
                st.markdown("**Weather:**")
                st.markdown(f"🌡️ High: {weather['temp_max']}°C")
                st.markdown(f"🌡️ Low: {weather['temp_min']}°C")
                st.markdown(f"☁️ {weather['condition']}")
    
    # Budget Breakdown
    st.markdown("---")
    st.markdown("### 💰 Budget Breakdown")
    
    budget = itinerary['budget']
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Flight", f"₹{budget['flight']}")
    with col2:
        st.metric("Hotel", f"₹{budget['hotel']}")
    with col3:
        st.metric("Food & Local", f"₹{budget['food_and_local']}")
    with col4:
        st.metric("**TOTAL**", f"₹{budget['total']}", delta=None)
    
    # Download option
    st.markdown("---")
    st.download_button(
        label="📥 Download Itinerary (JSON)",
        data=json.dumps(itinerary, indent=2),
        file_name=f"itinerary_{itinerary['trip_summary']['destination']}_{itinerary['trip_summary']['start_date']}.json",
        mime="application/json"
    )

if __name__ == "__main__":
    main()