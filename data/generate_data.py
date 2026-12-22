"""Generate a clearly-labelled SYNTHETIC Delhi property dataset.

These are NOT real 99acres listings. The schema mirrors the fields a 99acres
listing exposes so a real, permitted data feed could be dropped in later
without changing the rest of the pipeline.

Run:  python data/generate_data.py
"""
import json
import random
from pathlib import Path

random.seed(42)

# locality -> (zone, sale price per sq.ft in INR, flavour text, sub-areas)
LOCALITIES = {
    "Dwarka":          ("West Delhi",     9500, "well-planned sub-city with wide roads, metro connectivity and green parks", [f"Sector {i}" for i in (3, 6, 7, 10, 12, 19, 22, 23)]),
    "Janakpuri":       ("West Delhi",    13000, "established residential area with markets, hospitals and Blue Line metro", ["A Block", "B Block", "C Block", "D Block"]),
    "Uttam Nagar":     ("West Delhi",     6000, "affordable, busy locality with metro access and local markets", ["Mohan Garden", "Om Vihar", "Nawada"]),
    "Vikaspuri":       ("West Delhi",    10000, "quiet DDA colony with parks and good schools", ["E Block", "G Block", "KG-1"]),
    "Rajouri Garden":  ("West Delhi",    16000, "premium West Delhi locality known for shopping and restaurants", ["Main Market", "J Block"]),
    "Punjabi Bagh":    ("West Delhi",    17000, "upscale, green neighbourhood with large plots and clubs", ["East", "West"]),
    "Rohini":          ("North Delhi",   10000, "large planned residential area with sector-wise layout and metro", [f"Sector {i}" for i in (3, 7, 9, 13, 16, 24)]),
    "Pitampura":       ("North Delhi",   13000, "well-connected family locality near Netaji Subhash Place", ["Kohat Enclave", "Saraswati Vihar", "Maurya Enclave"]),
    "Model Town":      ("North Delhi",   14000, "old, leafy and peaceful residential colony", ["Phase 1", "Phase 2", "Phase 3"]),
    "Vasant Kunj":     ("South Delhi",   16000, "green, peaceful South Delhi enclave near malls and the airport", ["Sector A", "Sector B", "Sector C", "Pocket 7"]),
    "Saket":           ("South Delhi",   18000, "premium South Delhi area with malls, hospitals and metro", ["J Block", "M Block", "Press Enclave"]),
    "Lajpat Nagar":    ("South Delhi",   17000, "central South Delhi locality with a famous market and metro", ["Part 1", "Part 2", "Part 3", "Part 4"]),
    "Malviya Nagar":   ("South Delhi",   13000, "lively South Delhi neighbourhood close to Saket and IIT", ["Shivalik", "Geetanjali Enclave", "Main"]),
    "Greater Kailash": ("South Delhi",   25000, "upmarket South Delhi area with M-Block market and quiet lanes", ["GK 1", "GK 2"]),
    "Hauz Khas":       ("South Delhi",   22000, "upscale area near Deer Park and Hauz Khas Village, very green", ["Hauz Khas Enclave", "Green Park"]),
    "Mayur Vihar":     ("East Delhi",    11000, "planned East Delhi locality with group-housing societies", ["Phase 1", "Phase 2", "Phase 3"]),
    "Laxmi Nagar":     ("East Delhi",     8000, "busy, affordable East Delhi area with metro access", ["Shakarpur", "Main Vikas Marg"]),
    "Preet Vihar":     ("East Delhi",    12000, "well-kept East Delhi colony with parks", ["Main", "Vigyan Vihar"]),
    "Karol Bagh":      ("Central Delhi", 15000, "central Delhi commercial-cum-residential hub with metro", ["WEA", "Dev Nagar"]),
}

# Localities named in the brief get more inventory (realistic: these are high-volume markets).
POPULAR = {"Dwarka": 4, "Rohini": 3, "Janakpuri": 2, "Uttam Nagar": 2, "Vasant Kunj": 2,
           "Saket": 2, "Lajpat Nagar": 2, "Pitampura": 2}

AMENITY_POOL = ["Parking", "Lift", "24x7 Security", "Power Backup", "Park", "Gym",
                "Swimming Pool", "Club House", "Balcony", "Gated Society", "Visitor Parking",
                "Rainwater Harvesting", "Kids Play Area", "Modular Kitchen"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]
BHK_AREA = {1: (450, 650), 2: (750, 1100), 3: (1150, 1700), 4: (1800, 2600)}


def make_listing(idx: int) -> dict:
    locality = random.choices(list(LOCALITIES), weights=[POPULAR.get(l, 1) for l in LOCALITIES])[0]
    zone, psf, flavour, subs = LOCALITIES[locality]
    sub = random.choice(subs)
    bhk = random.choices([1, 2, 3, 4], weights=[15, 40, 33, 12])[0]
    area = random.randint(*BHK_AREA[bhk]) // 10 * 10
    ptype = random.choices(["Apartment", "Builder Floor", "Independent House"], weights=[60, 30, 10])[0]
    if bhk == 1 and random.random() < 0.3:
        ptype = "Studio Apartment"
    transaction = random.choices(["buy", "rent"], weights=[60, 40])[0]
    furnishing = random.choices(FURNISHING, weights=[35, 45, 20])[0]
    amenities = random.sample(AMENITY_POOL, k=random.randint(3, 7))
    if ptype == "Apartment" and random.random() < 0.8 and "Parking" not in amenities:
        amenities.insert(0, "Parking")
    possession = "Ready to Move" if transaction == "rent" or random.random() < 0.8 else "Under Construction"

    sale_price = area * psf * random.uniform(0.8, 1.2)
    if transaction == "buy":
        price = int(round(sale_price, -5))  # round to nearest lakh
    else:
        furnish_bump = {"Unfurnished": 1.0, "Semi-Furnished": 1.08, "Furnished": 1.2}[furnishing]
        price = int(round(sale_price * 0.0024 * furnish_bump, -3))  # monthly rent

    title = f"{bhk} BHK {ptype} for {'Sale' if transaction == 'buy' else 'Rent'} in {sub}, {locality}"
    floor = random.randint(0, 10)
    facing = random.choice(["East", "North", "North-East", "West", "South"])
    description = (f"{bhk} BHK {ptype.lower()} in {sub}, {locality} ({zone}) - a {flavour}. "
                   f"{area} sq.ft, {furnishing.lower()}, {facing}-facing, on floor {floor}. "
                   f"{possession}.")
    return {
        "property_id": f"SYN-DEL-{idx:04d}",
        "title": title,
        "price": price,
        "price_unit": "INR" if transaction == "buy" else "INR/month",
        "locality": locality,
        "sub_locality": sub,
        "zone": zone,
        "city": "New Delhi",
        "bhk": bhk,
        "area_sqft": area,
        "property_type": ptype,
        "furnishing": furnishing,
        "amenities": amenities,
        "description": description,
        "transaction_type": transaction,
        "possession_status": possession,
        "listing_url": None,      # synthetic: no real listing exists
        "image_url": None,
        "source": "SYNTHETIC - generated for demo, schema modelled on 99acres listings",
        "is_synthetic": True,
    }


def main(n: int = 200):
    listings, seen = [], set()
    i = 1
    while len(listings) < n:
        rec = make_listing(i)
        key = (rec["title"], rec["price"], rec["area_sqft"])  # dedupe
        if key not in seen:
            seen.add(key)
            listings.append(rec)
        i += 1
    out = Path(__file__).parent / "delhi_properties.json"
    out.write_text(json.dumps(listings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(listings)} synthetic listings to {out}")


if __name__ == "__main__":
    main()
