import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random

fake = Faker()

class SyntheticDataGenerator:
    def __init__(self, num_entities=50, days=7):
        self.num_entities = num_entities
        self.days = days
        self.start_time = datetime.now() - timedelta(days=self.days)
        
        self.entities = []
        for _ in range(num_entities):
            entity_type = random.choices(
                ['user', 'service_account', 'edge_device'], 
                weights=[0.7, 0.1, 0.2]
            )[0]
            self.entities.append({
                'entity_id': fake.uuid4(),
                'entity_type': entity_type,
                'habitual_ip': fake.ipv4(),
                'habitual_geo': f"{fake.latitude()},{fake.longitude()}",
                'os_fingerprint': f"{fake.windows_platform_token()} - MAC: {fake.mac_address()}"
            })

    def _generate_normal_event(self, entity, current_time):
        geo = entity['habitual_geo']
        ip = entity['habitual_ip']
        event_time = current_time + timedelta(microseconds=random.randint(0, 999999))
        
        # Controlled VPN noise keeps overlap realistic but not dominant.
        if random.random() < 0.06:
            geo = f"{fake.latitude()},{fake.longitude()}"
            ip = fake.ipv4()
            
        # Controlled typo noise for brute-force overlap.
        # This blurs the line for "Brute Force".
        auth = 'password'
        if random.random() < 0.12:
            auth = 'password_failed'

        return {
            'entity_id': entity['entity_id'],
            'entity_type': entity['entity_type'],
            'timestamp': event_time.isoformat(),
            'source_ip': ip,
            'geo_location': geo,
            'resource_accessed': fake.file_path(depth=3) if entity['entity_type'] == 'user' else f"/api/{fake.word()}",
            'auth_method': auth,
            'session_duration': round(random.uniform(5, 3600), 2),
            'command_sequence': 'None',
            'device_fingerprint': entity['os_fingerprint'],
            'label': 'normal'
        }

    def generate_baseline(self):
        logs = []
        for entity in self.entities:
            events_count = random.randint(50, 200)
            for _ in range(events_count):
                random_seconds = random.randint(0, self.days * 24 * 3600)
                event_time = self.start_time + timedelta(seconds=random_seconds)
                logs.append(self._generate_normal_event(entity, event_time))
        return pd.DataFrame(logs)

    def inject_brute_force(self, df, injection_rate=0.01):
        num_attacks = int(len(df) * injection_rate)
        attack_logs = []
        
        for _ in range(num_attacks):
            target = random.choice(self.entities)
            attack_time = self.start_time + timedelta(seconds=random.randint(0, self.days * 24 * 3600))
            malicious_ip = fake.ipv4()
            
            # INJECT NOISE: Vary the burst intensity (some brute forces are slow/stealthy)
            for i in range(random.randint(3, 15)): 
                # INJECT NOISE: Randomize the gap between attempts
                burst_time = attack_time + timedelta(seconds=i * random.randint(1, 10))
                event = self._generate_normal_event(target, burst_time)
                event.update({
                    'source_ip': malicious_ip,
                    'auth_method': 'password_failed',
                    'session_duration': 0.1,
                    'label': 'anomaly_brute_force'
                })
                attack_logs.append(event)
                
        return pd.concat([df, pd.DataFrame(attack_logs)], ignore_index=True)

    def inject_impossible_travel(self, df, injection_rate=0.005):
        num_attacks = int(len(df) * injection_rate)
        attack_logs = []
        
        for _ in range(num_attacks):
            target = random.choice([e for e in self.entities if e['entity_type'] == 'user'])
            base_time = self.start_time + timedelta(seconds=random.randint(0, self.days * 24 * 3600))
            
            event1 = self._generate_normal_event(target, base_time)
            
            # Majority of attacks are strong impossible travel; a minority are borderline.
            if random.random() < 0.70:
                time_gap_minutes = random.randint(2, 20)
            else:
                time_gap_minutes = random.randint(30, 120)

            event2 = self._generate_normal_event(target, base_time + timedelta(minutes=time_gap_minutes))

            # Force a substantial geospatial jump for most attacks.
            home_lat, home_lon = map(float, target['habitual_geo'].split(','))
            jump_lat = max(min(-home_lat + random.uniform(-8, 8), 89.0), -89.0)
            jump_lon = home_lon + random.uniform(120, 220)
            while jump_lon > 180:
                jump_lon -= 360

            if random.random() < 0.25:
                # Borderline variant to preserve realistic ambiguity.
                jump_lat = max(min(home_lat + random.uniform(-6, 6), 89.0), -89.0)
                jump_lon = home_lon + random.uniform(-15, 15)

            event2.update({
                'source_ip': fake.ipv4(),
                'geo_location': f"{jump_lat},{jump_lon}",
                'label': 'anomaly_impossible_travel'
            })
            
            attack_logs.extend([event1, event2])
            
        return pd.concat([df, pd.DataFrame(attack_logs)], ignore_index=True)

if __name__ == "__main__":
    print("Initializing Data Generator...")
    generator = SyntheticDataGenerator(num_entities=100, days=14)
    df = generator.generate_baseline()
    df = generator.inject_brute_force(df)
    df = generator.inject_impossible_travel(df, injection_rate=0.015)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    df.to_csv('../data/raw/synthetic_access_logs.csv', index=False)
    print("Data generation complete with noise injected!")
