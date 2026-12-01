#!/usr/bin/env python3
"""
Воспроизведение эксперимента: Размер графов вызовов Alibaba (SoCC '21, п. 3.1, Fig 3(a))

Цель: посчитать долю графов с более чем 40 уникальными микросервисами.

Данные: три архива MSCallGraph_*.tar.gz из data/
Формат CSV: ,traceid,timestamp,rpcid,um,rpctype,dm,interface,rt

Метрика: fraction_gt_40 = count(traceid с >40 уникальными узлами) / count(все валидные traceid)
"""

import tarfile
import io
from collections import defaultdict
from pathlib import Path


def is_valid_id(value: str) -> bool:
    """Проверяет, является ли ID непустым и не маркером пропуска"""
    if not value:
        return False
    lower = value.lower().strip()
    if lower in ('nan', 'null', 'unknown', 'unavailable', '-'):
        return False
    return True


def process_csv_stream(csv_content: bytes) -> tuple[set, int]:
    """
    Обрабатывает CSV-поток
    Возвращает (valid_traceids_set, invalid_rows_count)
    
    valid_traceids_set: множество уникальных traceid с хотя бы одной валидной строкой
    invalid_rows_count: количество строк, которые не учитываются в знаменателе (пустой traceid)
    """
    text = csv_content.decode('utf-8', errors='replace')
    
    lines = text.splitlines()
    if not lines:
        return set(), 0
    
    valid_traceids = set()
    invalid_rows = 0
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        parts = line.split(',')
        
        # Проверяем, что есть хотя бы traceid (индекс 1)
        if len(parts) < 2:
            invalid_rows += 1
            continue
        
        traceid = parts[1]
        
        # Пустой traceid - не учитываем в знаменателе
        if not traceid or traceid.strip() == '':
            invalid_rows += 1
            continue
        
        # Валидный traceid - добавляем в множество
        valid_traceids.add(traceid)
        
        # Собираем узлы (um и dm)
        nodes = set()
        
        if len(parts) >= 5:
            um = parts[4]
            if is_valid_id(um):
                nodes.add(um)
        
        if len(parts) >= 7:
            dm = parts[6]
            if is_valid_id(dm):
                nodes.add(dm)
    
    return valid_traceids, invalid_rows


def main():
    data_dir = Path('data')
    archives = sorted(data_dir.glob('MSCallGraph_*.tar.gz'))
    
    all_valid_traceids = set()
    total_invalid_rows = 0
    
    # Первый проход: считаем количество валидных traceid и invalid rows
    for archive in archives:
        print(f"Processing {archive.name}...", flush=True)
        
        with tarfile.open(archive, 'r:gz') as tar:
            csv_member = None
            for member in tar.getmembers():
                if member.isfile() and (member.name.endswith('.csv') or ',' in member.name):
                    csv_member = member
                    break
            
            if csv_member is None:
                print(f"  Warning: No CSV file found in {archive.name}")
                continue
            
            with tar.extractfile(csv_member) as f:
                if f is None:
                    print(f"  Warning: Could not extract {csv_member.name}")
                    continue
                
                content = f.read()
                valid_traceids, invalid_count = process_csv_stream(content)
                
                # Добавляем только новые traceid (исключаем дубликаты из других архивов)
                new_count = len(valid_traceids - all_valid_traceids)
                all_valid_traceids.update(valid_traceids)
                
                total_invalid_rows += invalid_count
                
                print(f"  Valid traceids: {len(valid_traceids)}, New: {new_count}")
    
    graphs_gt_40 = 0
    
    # Второй проход: строим графы для всех traceid
    print("Building graph sizes...", flush=True)
    
    traceid_nodes = defaultdict(set)
    
    for archive in archives:
        with tarfile.open(archive, 'r:gz') as tar:
            csv_member = None
            for member in tar.getmembers():
                if member.isfile() and (member.name.endswith('.csv') or ',' in member.name):
                    csv_member = member
                    break
            
            if csv_member is None:
                continue
            
            with tar.extractfile(csv_member) as f:
                if f is None:
                    continue
                
                content = f.read()
                text = content.decode('utf-8', errors='replace')
                
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split(',')
                    
                    if len(parts) < 2:
                        continue
                    
                    traceid = parts[1]
                    
                    # Пустой traceid - пропускаем
                    if not traceid or traceid.strip() == '':
                        continue
                    
                    nodes = set()
                    
                    if len(parts) >= 5:
                        um = parts[4]
                        if is_valid_id(um):
                            nodes.add(um)
                    
                    if len(parts) >= 7:
                        dm = parts[6]
                        if is_valid_id(dm):
                            nodes.add(dm)
                    
                    if traceid in traceid_nodes:
                        traceid_nodes[traceid].update(nodes)
                    else:
                        traceid_nodes[traceid] = nodes
    
    # Считаем метрику
    for traceid, nodes in traceid_nodes.items():
        if len(nodes) > 40:
            graphs_gt_40 += 1
    
    graphs_total = len(traceid_nodes)
    
    print(f"\nCOUNTS {graphs_gt_40} {graphs_total}")
    
    if graphs_total > 0:
        fraction = graphs_gt_40 / graphs_total
        print(f"METRIC fraction_gt_40 {fraction:.6f}")
    else:
        print("METRIC fraction_gt_40 0.000000")


if __name__ == '__main__':
    main()
