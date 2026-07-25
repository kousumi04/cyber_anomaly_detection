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
        
        # Pre-define entities to maintain consistent habitual patterns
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
        """Generates a single benign log event."""
        return {
            'entity_id': entity['entity_id'],
            'entity_type': entity['entity_type'],
            'timestamp': current_time.isoformat(),
            'source_ip': entity['habitual_ip'],
            'geo_location': entity['habitual_geo'],
            'resource_accessed': fake.file_path(depth=3) if entity['entity_type'] == 'user' else f"/api/{fake.word()}",
            'auth_method': random.choice(['password', 'token', 'certificate', 'biometric']),
            'session_duration': round(random.uniform(5, 3600), 2),
            'command_sequence': 'None',
            'device_fingerprint': entity['os_fingerprint'],
            'label': 'normal'
        }

    def generate_baseline(self):
        """Generates normal working patterns."""
        logs = []
        for entity in self.entities:
            # Simulate random log times across the days
            events_count = random.randint(50, 200)
            for _ in range(events_count):
                random_seconds = random.randint(0, self.days * 24 * 3600)
                event_time = self.start_time + timedelta(seconds=random_seconds)
                logs.append(self._generate_normal_event(entity, event_time))
        
        return pd.DataFrame(logs)

    def inject_brute_force(self, df, injection_rate=0.01):
        """Injects rapid repeated failed-auth attempts."""
        num_attacks = int(len(df) * injection_rate)
        attack_logs = []
        
        for _ in range(num_attacks):
            target = random.choice(self.entities)
            attack_time = self.start_time + timedelta(seconds=random.randint(0, self.days * 24 * 3600))
            malicious_ip = fake.ipv4()
            
            # Rapid burst of failures
            for i in range(random.randint(10, 30)):
                burst_time = attack_time + timedelta(seconds=i*2)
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
        """Injects logins from distant locations in an implausible timeframe."""
        num_attacks = int(len(df) * injection_rate)
        attack_logs = []
        
        for _ in range(num_attacks):
            target = random.choice([e for e in self.entities if e['entity_type'] == 'user'])
            base_time = self.start_time + timedelta(seconds=random.randint(0, self.days * 24 * 3600))
            
            # Event 1: Normal location
            event1 = self._generate_normal_event(target, base_time)
            
            # Event 2: Impossible travel (5 minutes later, different continent)
            event2 = self._generate_normal_event(target, base_time + timedelta(minutes=5))
            event2.update({
                'source_ip': fake.ipv4(),
                'geo_location': f"{fake.latitude()},{fake.longitude()}",
                'label': 'anomaly_impossible_travel'
            })
            
            attack_logs.extend([event1, event2])
            
        return pd.concat([df, pd.DataFrame(attack_logs)], ignore_index=True)

if __name__ == "__main__":
    print("Initializing Data Generator...")
    generator = SyntheticDataGenerator(num_entities=100, days=14)
    
    print("Generating normal baseline...")
    df = generator.generate_baseline()
    
    print("Injecting Brute Force anomalies...")
    df = generator.inject_brute_force(df)
    
    print("Injecting Impossible Travel anomalies...")
    df = generator.inject_impossible_travel(df)
    
    # Sort chronologically to simulate a real log stream
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    
    # Save out the generated data
    df.to_csv('../data/raw/synthetic_access_logs.csv', index=False)
    print(f"Data generation complete! {len(df)} records saved to data/raw/synthetic_access_logs.csv")
    print("\nClass Imbalance Breakdown:")
    print(df['label'].value_counts())