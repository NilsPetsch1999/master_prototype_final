import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Create controlled RelSynth integer configuration')
    parser.add_argument('--orders', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--generation-seed', type=int, default=42)
    args = parser.parse_args()
    if args.orders <= 0:
        parser.error('Orders must be positive')
    config_dir = ROOT / 'config' / 'relsynth_int'
    suffix = f'{args.orders}_seed_{args.seed}'
    source_path = config_dir / f'spec_{suffix}.yaml'
    output_path = config_dir / f'spec_controlled_{suffix}.yaml'
    rules_path = config_dir / f'inferred_rules_{suffix}.yaml'
    if output_path.exists():
        raise FileExistsError(output_path)
    spec = yaml.safe_load(source_path.read_text(encoding='utf-8'))
    entities = spec['entities']
    spec['name'] = f'olist_{args.orders}_int_controlled'
    spec['source'] = {'kind': 'parquet', 'path': f'../../data/prepared_int/orders_{suffix}'}
    spec['target'] = {'kind': 'parquet', 'path': f'../../results/relsynth_int/orders_{suffix}/pilot_001/raw'}
    for table, sequence in [('order_items', 'order_item_id'), ('order_payments', 'payment_sequential')]:
        entities[table]['keys'] = [{'attributes': ['order_id', sequence], 'primary': False}]
    for column in ['customer_unique_id', 'customer_zip_code_prefix', 'customer_city']:
        entities['customers']['attributes'][column] = {'kind': 'categorical'}
    entities['order_items']['attributes']['seller_id'] = {'kind': 'categorical'}
    entities['orders']['attributes']['order_estimated_delivery_date'] = {'kind': 'datetime'}
    inferred_rules = spec.get('rules', [])
    if not rules_path.exists():
        rules_path.write_text(yaml.safe_dump({'rules': inferred_rules}, sort_keys=False, allow_unicode=True), encoding='utf-8')
    spec['rules'] = []
    spec.setdefault('synthesis', {})
    spec['synthesis']['seed'] = args.generation_seed
    spec['synthesis']['scale'] = {'default': 1.0}
    spec.pop('review', None)
    with output_path.open('x', encoding='utf-8') as file:
        yaml.safe_dump(spec, file, sort_keys=False, allow_unicode=True)
    print('RELSYNTH INTEGER CONTROLLED CONFIGURATION')
    print(f'Tables: {len(entities)}')
    print(f'Relationships: {len(spec["relationships"])}')
    print(f'Disabled inferred rules: {len(inferred_rules)}')
    for table, entity in entities.items():
        for key in entity.get('keys', []):
            print(f'{table}: {key}')
    print(f'Generation seed: {args.generation_seed}')
    print(f'Configuration: {output_path}')
    print(f'Inferred rules: {rules_path}')
    print('Configuration created successfully.')


if __name__ == '__main__':
    main()
