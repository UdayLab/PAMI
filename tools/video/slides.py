"""How spoken text is written in the captions."""
import re
def written(t,d=None):
    from words import spoken
    if d and d.get('cls'): t=t.replace(spoken(d['name']),d['name'])
    for a,b in (('c m d','cmd'),('python dot e x e','python.exe'),('python dot org','python.org'),('three point ten','3.10')): t=t.replace(a,b)
    return re.sub(r'\b([A-Z]) (?=[A-Z]\b)',r'\1',t)
