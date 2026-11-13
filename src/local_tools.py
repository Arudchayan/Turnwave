"""Small deterministic tool router for the local JARVIS conversation.

The 2B model is good at phrasing, but a dedicated router is more reliable than
asking it to invent JSON tool calls. The router handles the high-value local
tools Turnwave already exposes: time/date, weather, hardware status, and memory.
"""
import json
import re
import time

from agent import AgentClient
from client import Turn


_DOMAIN_CORRECTIONS = (
    # LFM3's 2B ASR reliably confuses these technical/domain words. Keep the
    # correction narrow: it only fires in the exact surrounding phrase.
    (re.compile(r'\bgpu\s+(?:temperature|temp)\s+and\s+'
                r'(?:frame|ram|vam)\b', re.IGNORECASE),
     'GPU temperature and VRAM'),
    (re.compile(r'\btony\s+sark\b', re.IGNORECASE), 'Tony Stark'),
    (re.compile(r'\bprefers\s+british\s+'
                r'(?:undercover|under\s*state|understated)\b', re.IGNORECASE),
     'prefers British understatement'),
)


def correct_transcript(text):
    """Apply narrow domain-term corrections to a raw ASR transcript."""
    value = str(text or '')
    for pattern, replacement in _DOMAIN_CORRECTIONS:
        value = pattern.sub(replacement, value)
    return value


_TIMEZONE_PLACES = {
    'london': 'Europe/London', 'uk': 'Europe/London',
    'united kingdom': 'Europe/London', 'britain': 'Europe/London',
    'england': 'Europe/London', 'scotland': 'Europe/London',
    'wales': 'Europe/London', 'dublin': 'Europe/Dublin', 'ireland': 'Europe/Dublin',
    'paris': 'Europe/Paris', 'france': 'Europe/Paris',
    'berlin': 'Europe/Berlin', 'germany': 'Europe/Berlin',
    'munich': 'Europe/Berlin', 'frankfurt': 'Europe/Berlin',
    'madrid': 'Europe/Madrid', 'spain': 'Europe/Madrid',
    'barcelona': 'Europe/Madrid', 'rome': 'Europe/Rome', 'italy': 'Europe/Rome',
    'milan': 'Europe/Rome', 'zurich': 'Europe/Zurich', 'zürich': 'Europe/Zurich',
    'basel': 'Europe/Zurich', 'geneva': 'Europe/Zurich', 'switzerland': 'Europe/Zurich',
    'amsterdam': 'Europe/Amsterdam', 'netherlands': 'Europe/Amsterdam',
    'brussels': 'Europe/Brussels', 'belgium': 'Europe/Brussels',
    'lisbon': 'Europe/Lisbon', 'portugal': 'Europe/Lisbon',
    'vienna': 'Europe/Vienna', 'austria': 'Europe/Vienna',
    'prague': 'Europe/Prague', 'czechia': 'Europe/Prague',
    'warsaw': 'Europe/Warsaw', 'poland': 'Europe/Warsaw',
    'stockholm': 'Europe/Stockholm', 'sweden': 'Europe/Stockholm',
    'oslo': 'Europe/Oslo', 'norway': 'Europe/Oslo',
    'copenhagen': 'Europe/Copenhagen', 'denmark': 'Europe/Copenhagen',
    'helsinki': 'Europe/Helsinki', 'finland': 'Europe/Helsinki',
    'athens': 'Europe/Athens', 'greece': 'Europe/Athens',
    'istanbul': 'Europe/Istanbul', 'turkey': 'Europe/Istanbul',
    'moscow': 'Europe/Moscow', 'russia': 'Europe/Moscow',
    'dubai': 'Asia/Dubai', 'uae': 'Asia/Dubai',
    'mumbai': 'Asia/Kolkata', 'delhi': 'Asia/Kolkata',
    'new delhi': 'Asia/Kolkata', 'kolkata': 'Asia/Kolkata',
    'bangalore': 'Asia/Kolkata', 'india': 'Asia/Kolkata',
    'tokyo': 'Asia/Tokyo', 'japan': 'Asia/Tokyo', 'osaka': 'Asia/Tokyo',
    'beijing': 'Asia/Shanghai', 'shanghai': 'Asia/Shanghai', 'china': 'Asia/Shanghai',
    'hong kong': 'Asia/Hong_Kong', 'singapore': 'Asia/Singapore',
    'seoul': 'Asia/Seoul', 'south korea': 'Asia/Seoul', 'korea': 'Asia/Seoul',
    'bangkok': 'Asia/Bangkok', 'thailand': 'Asia/Bangkok',
    'sydney': 'Australia/Sydney', 'melbourne': 'Australia/Melbourne',
    'perth': 'Australia/Perth', 'australia': 'Australia/Sydney',
    'auckland': 'Pacific/Auckland', 'new zealand': 'Pacific/Auckland',
    'new york': 'America/New_York', 'nyc': 'America/New_York',
    'boston': 'America/New_York', 'washington': 'America/New_York',
    'washington dc': 'America/New_York', 'miami': 'America/New_York',
    'atlanta': 'America/New_York', 'philadelphia': 'America/New_York',
    'toronto': 'America/Toronto', 'montreal': 'America/Toronto',
    'chicago': 'America/Chicago', 'houston': 'America/Chicago',
    'dallas': 'America/Chicago', 'denver': 'America/Denver',
    'los angeles': 'America/Los_Angeles', 'la': 'America/Los_Angeles',
    'san francisco': 'America/Los_Angeles', 'sf': 'America/Los_Angeles',
    'seattle': 'America/Los_Angeles', 'portland': 'America/Los_Angeles',
    'vancouver': 'America/Vancouver', 'phoenix': 'America/Phoenix',
    'honolulu': 'Pacific/Honolulu', 'anchorage': 'America/Anchorage',
    'mexico city': 'America/Mexico_City', 'sao paulo': 'America/Sao_Paulo',
    'são paulo': 'America/Sao_Paulo', 'rio de janeiro': 'America/Sao_Paulo',
    'buenos aires': 'America/Argentina/Buenos_Aires',
    'utc': 'UTC', 'gmt': 'UTC', 'universal time': 'UTC',
}
_EVENT_TIME = re.compile(
    r'\b(?:(?:what|which)\b[^.?!]*\b(?:time|date|day)\b|when\b)[^.?!]*\b'
    r'(?:meeting|train|flight|bus|call|appointment|party|game|match|show|'
    r'event|class|interview|exam|deadline|concert|ceremony|wedding|lesson|'
    r'lecture|session|standup|stand-up|review|launch|dinner|lunch|'
    r'reservation|booking|check-?in)\b'
    r'|\b(?:meeting|train|flight|bus|appointment|interview|exam|deadline|'
    r'concert|ceremony|wedding|lesson|lecture|standup|stand-up|'
    r'reservation|booking|check-?in)\b[^.?!]*\b(?:time|date|day)\b',
    re.IGNORECASE)
_TIME_QUERY = re.compile(
    r"\b(?:what(?:'s| is)? the time|what time(?: is it| is it now)?|"
    r"time is it|tell me the time|current time|"
    r"do you know the (?:time|date|day)|have you got the time|"
    r"what(?:'s| is)? the (?:date|day)(?: today| is it)?|"
    r"what day(?: of the week)?(?: is it)?(?: today)?|"
    r"what date(?: is it)?(?: today)?|"
    r"what(?:'s| is)? today'?s? (?:date|day)|"
    r"tell me the (?:date|day)|give me the (?:date|day)|"
    r"today'?s? date|date today|current date)\b",
    re.IGNORECASE)
_TIME_PLACE = re.compile(r'\b(?:in|at|for)\s+(.+)$', re.IGNORECASE)
_TIME_PLACE_SUFFIX = re.compile(
    r'^\s*(?:the\s+)?(.+?)\s+time\b[\s?.!]*$', re.IGNORECASE)
_TIME_TRAILING = re.compile(
    r'(?:^|\s+)(?:right now|now|today|tomorrow|tonight|currently|please|sir|'
    r'this (?:morning|afternoon|evening|weekend)|'
    r'(?:in|at) the (?:morning|afternoon|evening)|'
    r'on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|'
    r'the moment|the (?:morning|afternoon|evening)|'
    r'at the moment)\s*$', re.IGNORECASE)
_TIME_LEADING = re.compile(r'^(?:the\s+)+', re.IGNORECASE)
_TIME_MULTI = re.compile(r'\s+(?:and|&|plus|versus|vs\.?)\s+|/', re.IGNORECASE)
_WEATHER_INTENT = re.compile(
    r'\b(?:weather|forecast|rain|raining|snow|snowing|umbrella)\b',
    re.IGNORECASE)
_WEATHER_STATEMENT = re.compile(
    r'\b(?:weather|forecast|temperature)\b[^?]*\b(?:is|was|has been|looks|feels)\b',
    re.IGNORECASE)
_WEATHER_QUESTION = re.compile(
    r'\b(?:what|how|will|do|does|can|could|would|should|tell|give|show)\b|\?',
    re.IGNORECASE)
_TEMP_INTENT = re.compile(
    r'\b(?:temperature|how\s+(?:hot|cold)|degrees?)\b', re.IGNORECASE)
_WEATHER_COUNTRIES = {
    'uk': 'London', 'united kingdom': 'London', 'england': 'London',
    'scotland': 'Edinburgh', 'wales': 'Cardiff', 'ireland': 'Dublin',
    'usa': 'Washington', 'u.s.a': 'Washington', 'us': 'Washington',
    'united states': 'Washington', 'united states of america': 'Washington',
    'america': 'Washington', 'canada': 'Ottawa', 'australia': 'Sydney',
    'new zealand': 'Auckland', 'russia': 'Moscow', 'france': 'Paris',
    'germany': 'Berlin', 'spain': 'Madrid', 'italy': 'Rome',
    'japan': 'Tokyo', 'china': 'Beijing', 'india': 'New Delhi',
    'brazil': 'Brasilia',
}
_WEATHER_TAG = re.compile(
    r'\s*[,;]?\s*(?:isn\'?t it|is it not|right|correct|eh|huh|okay|ok|'
    r'yeah|yes|no)\s*\?*\s*$', re.IGNORECASE)
_WEATHER_POSSESSIVE = re.compile(
    r"\b([\w\u00c0-\uffff][\w\u00c0-\uffff .'-]*?)'s\s+(?:weather|forecast)\b",
    re.IGNORECASE)
_WEATHER_ADJECTIVES = frozenset({
    'nice', 'good', 'bad', 'great', 'terrible', 'awful', 'fine', 'cold',
    'hot', 'warm', 'cool', 'sunny', 'rainy', 'cloudy', 'windy', 'snowy',
    'clear', 'foggy', 'stormy', 'humid', 'dry', 'wet', 'pleasant',
    'miserable', 'lovely', 'beautiful', 'okay', 'alright',
})
_WEATHER_ADJECTIVE_TRAILING = re.compile(
    r'\s+(?:' + '|'.join(sorted(_WEATHER_ADJECTIVES, key=len, reverse=True)) +
    r')\s*[?.!]*$', re.IGNORECASE)
_WEATHER_LEADING = re.compile(
    r'^(?:(?:like|is|was|will be|going to be|be|the|a|an|of|for|in|at|'
    r'around|near|today|tomorrow|tonight|this|next|right now|currently|'
    r'please|and|or|also|what about)\b[\s,;:.-]*)+',
    re.IGNORECASE)
_WEATHER_TRAILING = re.compile(
    r'\s+(?:(?:today|tomorrow|tonight|now|currently|right now|outside|inside|'
    r'please|sir|like|at the moment|for the rest of the day|over the weekend|'
    r'(?:today|tomorrow|tonight) (?:morning|afternoon|evening|night)|'
    r'this (?:morning|afternoon|evening|weekend|week)|'
    r'next (?:week|weekend|month|monday|tuesday|wednesday|thursday|friday|'
    r'saturday|sunday)|'
    r'at \d{1,2}(?::\d{2})?\s*(?:am|pm)?|'
    r'on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|'
    r'in the (?:morning|afternoon|evening))\b[\s,;:.-]*)+$',
    re.IGNORECASE)
_CONJUNCTION = re.compile(r'\s+(?:and|&|plus|also)\s+', re.IGNORECASE)
_QUALIFIED_TIMEZONES = {
    'london ontario': 'America/Toronto',
    'london ont': 'America/Toronto',
    'london canada': 'America/Toronto',
    'paris canada': 'America/Toronto',
    'perth scotland': 'Europe/London',
    'perth canada': 'America/Toronto',
    'perth ontario': 'America/Toronto',
    'paris texas': 'America/Chicago',
    'portland maine': 'America/New_York',
    'portland oregon': 'America/Los_Angeles',
    'melbourne florida': 'America/New_York',
    'washington d c': 'America/New_York',
    'washington dc': 'America/New_York',
    'washington state': 'America/Los_Angeles',
    'london england': 'Europe/London',
    'london uk': 'Europe/London',
    'paris france': 'Europe/Paris',
    'tokyo japan': 'Asia/Tokyo',
    'sydney australia': 'Australia/Sydney',
    'melbourne australia': 'Australia/Melbourne',
    'moscow russia': 'Europe/Moscow',
    'new york usa': 'America/New_York',
    'los angeles california': 'America/Los_Angeles',
    'san francisco california': 'America/Los_Angeles',
    'seattle washington': 'America/Los_Angeles',
    'chicago illinois': 'America/Chicago',
    'boston massachusetts': 'America/New_York',
    'miami florida': 'America/New_York',
    'dallas texas': 'America/Chicago',
    'houston texas': 'America/Chicago',
    'denver colorado': 'America/Denver',
    'phoenix arizona': 'America/Phoenix',
    'toronto ontario': 'America/Toronto',
    'vancouver british columbia': 'America/Vancouver',
    'montreal quebec': 'America/Toronto',
    'sao paulo brazil': 'America/Sao_Paulo',
    'mexico city mexico': 'America/Mexico_City',
    'buenos aires argentina': 'America/Argentina/Buenos_Aires',
    'dubai uae': 'Asia/Dubai',
    'mumbai india': 'Asia/Kolkata',
    'new delhi india': 'Asia/Kolkata',
    'beijing china': 'Asia/Shanghai',
    'shanghai china': 'Asia/Shanghai',
    'hong kong china': 'Asia/Hong_Kong',
    'seoul south korea': 'Asia/Seoul',
    'bangkok thailand': 'Asia/Bangkok',
    'auckland new zealand': 'Pacific/Auckland',
    'honolulu hawaii': 'Pacific/Honolulu',
    'anchorage alaska': 'America/Anchorage',
}
_MULTI_ZONE_PLACES = frozenset({
    'australia', 'russia', 'canada', 'usa', 'us', 'united states',
    'united states of america', 'china', 'brazil', 'mexico',
})
_AMBIGUOUS_TIMEZONES = frozenset({'washington'})
_US_STATES = frozenset({
    'california', 'oregon', 'washington', 'texas', 'florida', 'maine',
    'new york', 'illinois', 'ohio', 'georgia', 'arizona', 'colorado',
    'massachusetts', 'pennsylvania', 'michigan', 'north carolina',
    'virginia', 'nevada', 'utah', 'tennessee', 'indiana', 'missouri',
    'maryland', 'wisconsin', 'minnesota', 'louisiana', 'alabama',
    'kentucky', 'oklahoma', 'connecticut', 'iowa', 'arkansas',
    'mississippi', 'kansas', 'new mexico', 'nebraska', 'idaho',
    'west virginia', 'hawaii', 'new hampshire', 'rhode island',
    'montana', 'delaware', 'south dakota', 'north dakota', 'alaska',
    'vermont', 'wyoming',
})
_CANADA_PROVINCES = frozenset({
    'ontario', 'quebec', 'british columbia', 'alberta', 'manitoba',
    'saskatchewan', 'nova scotia', 'new brunswick', 'newfoundland',
    'prince edward island',
})
_NORTH_AMERICAN_QUALIFIERS = _US_STATES | _CANADA_PROVINCES
_TIMEZONE_QUALIFIERS = frozenset({
    'uk', 'england', 'scotland', 'wales', 'ireland', 'japan', 'france',
    'germany', 'italy', 'spain', 'canada', 'usa', 'us', 'united states',
    'australia', 'brazil', 'mexico', 'china', 'russia', 'india',
    'argentina', 'thailand', 'south korea', 'korea', 'new zealand',
    'uae', 'dubai', 'netherlands', 'belgium', 'switzerland', 'sweden',
    'norway', 'denmark', 'finland', 'portugal', 'greece', 'turkey',
    'egypt', 'south africa', 'singapore', 'malaysia', 'indonesia',
    'philippines', 'city',
}) | _NORTH_AMERICAN_QUALIFIERS
_TIMEZONE_PLACES.update(_QUALIFIED_TIMEZONES)
_STATE_ABBREVIATIONS = {
    'ny': 'new york', 'il': 'illinois', 'tx': 'texas', 'me': 'maine',
    'on': 'ontario', 'ca': 'california', 'or': 'oregon', 'wa': 'washington',
    'fl': 'florida', 'ma': 'massachusetts', 'pa': 'pennsylvania',
    'oh': 'ohio', 'ga': 'georgia', 'az': 'arizona', 'co': 'colorado',
    'mi': 'michigan', 'nc': 'north carolina', 'va': 'virginia',
    'nv': 'nevada', 'ut': 'utah', 'tn': 'tennessee', 'in': 'indiana',
    'mo': 'missouri', 'md': 'maryland', 'wi': 'wisconsin',
    'mn': 'minnesota', 'la': 'louisiana', 'al': 'alabama',
    'ky': 'kentucky', 'ok': 'oklahoma', 'ct': 'connecticut', 'ia': 'iowa',
    'ar': 'arkansas', 'ms': 'mississippi', 'ks': 'kansas',
    'nm': 'new mexico', 'ne': 'nebraska', 'id': 'idaho',
    'wv': 'west virginia', 'hi': 'hawaii', 'nh': 'new hampshire',
    'ri': 'rhode island', 'mt': 'montana', 'de': 'delaware',
    'sd': 'south dakota', 'nd': 'north dakota', 'ak': 'alaska',
    'vt': 'vermont', 'wy': 'wyoming', 'qc': 'quebec',
    'bc': 'british columbia', 'ab': 'alberta', 'mb': 'manitoba',
    'sk': 'saskatchewan', 'ns': 'nova scotia', 'nb': 'new brunswick',
    'nl': 'newfoundland', 'pe': 'prince edward island',
}
_COUNTRY_ALIASES = {
    'usa': 'usa', 'us': 'usa', 'united states': 'usa',
    'united states of america': 'usa', 'america': 'usa',
    'uk': 'uk', 'england': 'uk', 'britain': 'uk',
    'great britain': 'uk', 'scotland': 'uk', 'wales': 'uk',
    'canada': 'canada', 'australia': 'australia', 'france': 'france',
    'japan': 'japan', 'germany': 'germany', 'italy': 'italy',
    'spain': 'spain', 'russia': 'russia', 'china': 'china',
    'india': 'india', 'brazil': 'brazil', 'mexico': 'mexico',
    'new zealand': 'new zealand', 'south korea': 'south korea',
    'uae': 'uae',
}
_CITY_COUNTRY = {
    'london': 'uk', 'paris': 'france', 'melbourne': 'australia',
    'sydney': 'australia', 'tokyo': 'japan', 'toronto': 'canada',
    'new york': 'usa', 'chicago': 'usa', 'los angeles': 'usa',
    'san francisco': 'usa', 'boston': 'usa', 'miami': 'usa',
    'washington': 'usa', 'portland': 'usa', 'seattle': 'usa',
    'perth': 'australia',
    'dallas': 'usa', 'houston': 'usa', 'denver': 'usa',
    'phoenix': 'usa', 'moscow': 'russia', 'berlin': 'germany',
    'rome': 'italy', 'madrid': 'spain', 'cairo': 'egypt',
    'dubai': 'uae', 'mumbai': 'india', 'new delhi': 'india',
    'beijing': 'china', 'shanghai': 'china', 'hong kong': 'china',
    'seoul': 'south korea', 'singapore': 'singapore',
    'bangkok': 'thailand', 'auckland': 'new zealand',
}


class LocalTools:
    _WEATHER_NON_PLACES = frozenset({
        'like', 'is', 'in', 'for', 'at', 'the', 'of', 'around', 'near',
        'nice', 'good', 'bad', 'great', 'terrible', 'awful', 'fine', 'cold',
        'hot', 'warm', 'cool', 'sunny', 'rainy', 'cloudy', 'windy', 'snowy',
        'clear', 'foggy', 'stormy', 'humid', 'dry', 'wet', 'pleasant',
        'miserable', 'lovely', 'beautiful', 'okay', 'alright', 'outside',
        'inside', 'today', 'tomorrow', 'tonight', 'now', 'currently',
        'morning', 'afternoon', 'evening', 'weekend', 'week', 'month',
        'rain', 'raining', 'snow', 'snowing', 'umbrella', 'weather', 'forecast',
        'going', 'be', 'will', 'it', 'what', 'how', 'doing', 'having',
        'been', 'is', 'was', 'are', 'were', 'room', 'home', 'house',
        'garden', 'office', 'server', 'kitchen', 'bedroom', 'garage',
        'bathroom', 'hall', 'porch', 'balcony', 'attic', 'basement',
        'living room', 'dining room', 'server room', 'hotel', 'car',
        'classroom', 'apartment', 'flat', 'dorm', 'cabin', 'tent',
        'train', 'plane', 'bus',
    })
    _RECALL_QUESTION = re.compile(
        r'\b(?:what|where|when|who|which|why|how|do|did|does|can|could|'
        r'would|will)\s+(?:you\s+)?(?:remember|recall|remind\s+me)\b'
        r'|\b(?:what|anything)\s+(?:do\s+you\s+)?remember\b'
        r"|\bwhat(?:'s| is) my (?:name|cat'?s? name|sister'?s? name|"
        r"brother'?s? name|wife'?s? name|husband'?s? name|partner'?s? name)\b"
        r'|\bwhat do i (?:like|prefer)\b'
        r'|\bwhat did i (?:tell|say|mention|ask)\b'
        r'|\bwhat do you know about me\b'
        r'|\bwhat have you (?:remembered|saved)\b'
        r'|\bwhat are my (?:memories|preferences)\b'
        r'|\bwhat do i remember\b'
        r'|\bwhat did we (?:discuss|talk about)\b'
        r'|\bwho am i\b'
        r"|\bwhat(?:'s| is) my (?:favorite|favourite)\b"
        r"|\bwhat(?:'s| is) my (?:dog|cat|pet|car|sister|brother|wife|"
        r"husband|mother|father|partner)(?:'s)? (?:name|breed|color|colour)\b"
        r'|\brecall\b|\b(?:your|saved|long[- ]term)\s+memory\b',
        re.IGNORECASE)
    _RECALL_QUERY = re.compile(
        r'\b(?:remember|recall|remind\s+me)\b(?:\s+(?:that|about|of|where|'
        r'when|who|what|why|how|which))?\s*(.+)$',
        re.IGNORECASE)
    _RECALL_STOPWORDS = frozenset({
        'a', 'an', 'the', 'what', 'that', 'this', 'is', 'are', 'was', 'were',
        'do', 'did', 'does', 'can', 'could', 'would', 'will', 'you', 'i', 'me',
        'my', 'your', 'our', 'about', 'of', 'to', 'for', 'please', 'sir',
        'in', 'on', 'at', 'with', 'from', 'it', 'has', 'have', 'had',
        'where', 'when', 'who', 'whom', 'whose', 'which', 'why', 'how',
        'anything', 'something', 'everything', 'thing', 'things', 'know',
        'remember', 'recall', 'remind', 'memory', 'memories', 'saved', 'fact',
        'facts', 'tell', 'show', 'give', 'stuff', 'told', 'said', 'say',
        'discuss', 'discussed', 'mention', 'mentioned', 'remembered',
        'am', 'preferences', 'preference', 'we', 'talk',
    })
    _REMEMBER_PLACEHOLDERS = frozenset({
        'that', 'this', 'it', 'my name', 'name', 'me', 'something', 'anything',
        'stuff', 'things', 'this thing', 'that thing',
    })
    _REMEMBER = re.compile(
        r'^\s*(?:(?:okay|ok|hey|hi|jarvis|sir)\b[\s,]*)*'
        r'(?:(?:please|kindly)\b[\s,]*)?'
        r'(?:(?:i\s+(?:want|need)\s+you\s+to\s+)?'
        r'(?:(?:could|can|would|will)\s+you\s+(?:please\s+)?)?)'
        r'remember\b\s*(?:that\b)?\s*[,;:]?\s*(.+?)\s*$',
        re.IGNORECASE)
    _REMEMBER_REJECT = re.compile(
        r'^(?:when|if|to|where|what|who|which|why|how)\b', re.IGNORECASE)
    _CLEAR_VERB = re.compile(
        r'^\s*(?:(?:please|kindly)\s+)?'
        r'(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?'
        r'(?:clear|erase|wipe|delete|remove|forget)\b',
        re.IGNORECASE)
    _CLEAR_ALL_TARGET = re.compile(
        r'\b(?:memory|memories|remembered|remember|facts?|everything|all|'
        r'what you (?:know|remember)|about me)\b', re.IGNORECASE)
    _FORGET_SPECIFIC = re.compile(
        r'^\s*(?:(?:please|kindly)\s+)?'
        r'(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?'
        r'(?:forget|erase|delete|remove)\b\s*(?:about\s+|the\s+fact\s+(?:that\s+)?)?(.+?)\s*$',
        re.IGNORECASE)
    _NEGATED = re.compile(
        r"\b(?:don'?t|do not|never|not|without)\b", re.IGNORECASE)
    _CONFIRM_YES = re.compile(
        r'^\s*(?:yes|yeah|yep|confirm|affirmative|do it|go ahead|please do|'
        r'sure)\b[\s,.!]*(?:please\s+)?'
        r'(?:(?:do\s+it|go\s+ahead|clear\s+it|erase\s+it|wipe\s+it))?'
        r'[.!]*\s*$', re.IGNORECASE)
    _CONFIRM_NO = re.compile(
        r'^\s*(?:no|nope|cancel|stop|never mind|nevermind|leave it|'
        r'do not|don\'t)\b[\s,.!]*.*$', re.IGNORECASE)
    _CLEAR_PENDING_S = 120.0

    def __init__(self, memory_path=None):
        self.toolbox = AgentClient(
            key=None, model='local', provider='custom', local_tools=True,
            search_provider='none', persona='jarvis', memory_path=memory_path)
        self.last = None
        self._pending_clear = None

    @staticmethod
    def _clean(text):
        return re.sub(r'\s+', ' ', str(text or '')).strip()

    @staticmethod
    def _place_key(text):
        key = re.sub(r'[^\w\s-]+', ' ', str(text or '').casefold())
        return re.sub(r'\s+', ' ', key).strip()

    @classmethod
    def _time_request(cls, lower):
        """Return (is_time, place, refusal).

        Places are accepted with or without a preposition and with country
        qualifiers ("Tokyo Japan", "Paris, France"). Multiple distinct zones
        are refused instead of silently answering for one of them. Calendar
        and schedule questions ("what day is the meeting?") are not clock
        queries and fall through to the model.
        """
        lower = re.sub(
            r'\b(?:at\s+the\s+moment|right\s+now|currently)\b', ' ', lower)
        if _EVENT_TIME.search(lower):
            return False, '', None
        matched = bool(_TIME_QUERY.search(lower))
        if not matched:
            suffix = _TIME_PLACE_SUFFIX.match(lower)
            if suffix:
                candidate = cls._clean_time_place(suffix.group(1))
                resolved, multiple = cls._resolve_place(candidate)
                if resolved or multiple:
                    matched = True
                else:
                    return False, '', None
            else:
                return False, '', None
        place = ''
        match = _TIME_PLACE.search(lower)
        if match:
            place = match.group(1)
        else:
            remainder = _TIME_QUERY.sub(' ', lower, count=1)
            remainder = re.sub(r'\btime\b', ' ', remainder, flags=re.IGNORECASE)
            remainder = re.sub(r'\b(?:is it|is|the)\b', ' ', remainder,
                               flags=re.IGNORECASE)
            place = remainder
        place = cls._clean_time_place(place)
        resolved, multiple = cls._resolve_place(place) if place else (None, False)
        if multiple:
            return True, '', 'multiple_timezones'
        return True, place, None

    @classmethod
    def _clean_time_place(cls, place):
        value = str(place or '').strip()
        while True:
            stripped = _TIME_TRAILING.sub('', value).strip(' .,?!')
            if stripped == value:
                break
            value = stripped
        value = _TIME_LEADING.sub('', value).strip(' .,?!')
        # "What is the current time?" leaves "what is the" once the matched
        # phrase is removed. Those are not a place name.
        value = re.sub(
            r'^(?:what(?:\'s| is)?|what|is|the|current|exact|tell|me|do|you|'
            r'know|have|got)\b[\s,.;:?!-]*', '', value, flags=re.IGNORECASE)
        value = re.sub(r'\s+', ' ', value).strip(' .,?!')
        return value

    @classmethod
    def _resolve_place(cls, place):
        """Resolve a place phrase to a timezone key.

        Returns ``(key, multiple)``. Country qualifiers, commas, and city
        suffixes are tolerated; two different recognized zones return
        ``(None, True)``.
        """
        text = cls._place_key(place)
        if not text:
            return None, False
        words = text.split()
        if words and words[-1] in _STATE_ABBREVIATIONS:
            text = ' '.join(words[:-1] + [_STATE_ABBREVIATIONS[words[-1]]])
        parts = [part.strip() for part in _TIME_MULTI.split(text) if part.strip()]
        if len(parts) > 1:
            keys = []
            for part in parts:
                key, _ = cls._resolve_place(part)
                if key:
                    keys.append(key)
            if len({_TIMEZONE_PLACES[key] for key in keys}) > 1:
                return None, True
            if keys:
                return keys[0], False
        if text in _QUALIFIED_TIMEZONES:
            # Return the place key; dispatch resolves it through the main map.
            return text, False
        if text in _MULTI_ZONE_PLACES:
            return None, True
        if text in _AMBIGUOUS_TIMEZONES:
            return None, True
        if text in _TIMEZONE_PLACES:
            return text, False
        # "Tokyo Japan", "London UK", "Paris, France". A recognized city with
        # an unknown or conflicting qualifier is refused rather than silently
        # returning another country's time.
        words = text.split()
        for cut in range(1, len(words)):
            prefix = ' '.join(words[:cut])
            suffix = ' '.join(words[cut:])
            if prefix in _TIMEZONE_PLACES:
                if suffix not in _TIMEZONE_QUALIFIERS:
                    return None, False
                if (suffix in _NORTH_AMERICAN_QUALIFIERS
                        and not _TIMEZONE_PLACES[prefix].startswith('America/')):
                    return None, False
                country = _COUNTRY_ALIASES.get(suffix)
                expected = _CITY_COUNTRY.get(prefix)
                if country and expected and country != expected:
                    return None, False
                return prefix, False
            if suffix in _TIMEZONE_PLACES:
                if prefix not in _TIMEZONE_QUALIFIERS:
                    return None, False
                if (prefix in _NORTH_AMERICAN_QUALIFIERS
                        and not _TIMEZONE_PLACES[suffix].startswith('America/')):
                    return None, False
                country = _COUNTRY_ALIASES.get(prefix)
                expected = _CITY_COUNTRY.get(suffix)
                if country and expected and country != expected:
                    return None, False
                return suffix, False
        comma = [part.strip() for part in re.split(r'[,;]', text) if part.strip()]
        for part in comma:
            if part in _TIMEZONE_PLACES:
                return part, False
        # Longest known place contained as a whole-word phrase.
        matches = []
        for key in _TIMEZONE_PLACES:
            if re.search(r'(?<!\w)' + re.escape(key) + r'(?!\w)', text):
                matches.append(key)
        if matches:
            return max(matches, key=len), False
        return None, False

    @classmethod
    def _weather_location(cls, lower):
        text = (str(lower or '').replace('’', "'").replace('‘', "'")
                .replace('“', '"').replace('”', '"').strip())
        text = re.sub(r"\b(weather|forecast)'s\b", r'\1 is', text,
                      flags=re.IGNORECASE)
        if re.search(r'\b(?:gpu|cpu|vram|ram|processor|graphics|nvidia|'
                     r'video card|system status|hardware)\b', text):
            # Hardware telemetry is not weather, even when it says "degrees".
            return ''
        weather_cue = bool(_WEATHER_INTENT.search(text))
        temperature_cue = bool(
            _TEMP_INTENT.search(text)
            and re.search(r'\b(?:in|at|for|around|near)\s+\S', text))
        if not weather_cue and not temperature_cue:
            return ''
        # Statements about the weather, exclamations and tag questions are
        # conversation, not lookup requests.
        if re.match(r'^(?:nice|good|bad|great|lovely|beautiful|terrible|awful|'
                    r'fine|miserable)\s+weather\b', text, re.IGNORECASE):
            return ''
        if re.search(r"\b(?:weather|forecast)\s+(?:is|was)\b.*\b"
                     r"(?:isn'?t it|right|huh|eh)\b", text, re.IGNORECASE):
            return ''
        if (_WEATHER_STATEMENT.search(text)
                and not re.match(r'^(?:what|how|will|do|does|is|are|can|could|'
                                 r'would|should|tell|give|show)\b', text)):
            return ''
        candidate = ''
        possessive = _WEATHER_POSSESSIVE.search(text)
        if possessive:
            candidate = cls._clean_weather_place(possessive.group(1))
        weather = re.search(r'\b(?:weather|forecast)\b(.*)$', text, re.IGNORECASE)
        if not candidate and weather:
            candidate = cls._extract_place(weather.group(1))
        if not candidate:
            # Rain/umbrella questions need an explicit place preposition;
            # otherwise "will it rain" would be mistaken for a location.
            candidate = cls._extract_place(text, require_preposition=True)
        if not candidate:
            return ''
        # A second question or sentence is not part of the place name.
        candidate = re.split(
            r'\?\s*|(?<=[a-z])\.\s+(?=[A-Z])', candidate, maxsplit=1)[0]
        if re.search(r'\s+or\s+', candidate, re.IGNORECASE):
            return ''
        candidate = _CONJUNCTION.split(candidate)[0].strip(' .,?!\'"')
        candidate = cls._clean_weather_place(candidate)
        candidate = _WEATHER_COUNTRIES.get(candidate.casefold(), candidate)
        if not candidate:
            return ''
        allowed_nice = False
        if candidate.casefold() == 'nice':
            # "Nice" is a city only after an explicit place preposition;
            # "the weather is nice" remains a statement, not a lookup.
            if not re.search(r'\b(?:in|for|at|around|near)\s+(?:the\s+)?nice\b',
                             text, re.IGNORECASE):
                return ''
            allowed_nice = True
        if candidate in cls._WEATHER_NON_PLACES and not allowed_nice:
            return ''
        if not allowed_nice and all(
                word in cls._WEATHER_NON_PLACES
                for word in re.findall(r"[^\W_]+", candidate, re.UNICODE)):
            return ''
        return candidate[:80]

    @classmethod
    def _clean_weather_place(cls, candidate):
        candidate = str(candidate or '').strip(' .,?!\'"')
        candidate = _WEATHER_TAG.sub('', candidate).strip(' .,?!\'"')
        while True:
            stripped = _WEATHER_LEADING.sub('', candidate)
            stripped = _WEATHER_TRAILING.sub('', stripped).strip(' .,?!\'"')
            stripped = _WEATHER_ADJECTIVE_TRAILING.sub('', stripped).strip(' .,?!\'"')
            if stripped == candidate:
                break
            candidate = stripped
        candidate = _TIME_LEADING.sub('', candidate)
        return re.sub(r'\s+', ' ', candidate).strip()

    @classmethod
    def _extract_place(cls, text, require_preposition=False):
        match = re.search(r'\b(?:in|for|at|around|near|to)\s+(.+)$', text,
                          re.IGNORECASE)
        if not match:
            if require_preposition:
                return ''
            candidate = text
        else:
            candidate = match.group(1)
        return cls._clean_weather_place(candidate)

    @staticmethod
    def _status_request(lower):
        """Return (metric, requested_facets) for hardware status questions."""
        gpu_cue = bool(re.search(
            r'\b(?:gpu|vram|nvidia|graphics|video card|video memory)\b', lower))
        ram_cue = bool(re.search(r'\b(?:ram|memory)\b', lower))
        # "GPU memory" and "video memory" are VRAM, not system RAM, unless
        # RAM was requested explicitly alongside them.
        if (gpu_cue
                and re.search(r'\b(?:video memory|vram)\b|\bgpu\s+'
                              r'(?:memory|vram)\b', lower)
                and not re.search(r'\bram\b', lower)):
            ram_cue = False
        cpu_cue = bool(re.search(r'\b(?:cpu|processor)\b', lower))
        disk_cue = bool(re.search(
            r'\b(?:disk|storage|hard drive|hard disk|free space)\b', lower))
        metrics = set()
        if gpu_cue:
            metrics.add('gpu')
        if ram_cue:
            metrics.add('ram')
        if cpu_cue:
            metrics.add('cpu')
        if disk_cue:
            metrics.add('disk')
        temp_cue = bool(re.search(r'\b(?:temperature|temp)\b', lower))
        if (not metrics and temp_cue
                and re.search(r'\b(?:system|machine|computer|server|hardware)\b',
                              lower)):
            metrics.add('gpu')
        if not metrics and re.search(
                r'\b(?:system status|hardware|system health)\b', lower):
            metric = 'all'
        elif len(metrics) > 1:
            metric = 'all'
        elif metrics:
            metric = next(iter(metrics))
        else:
            return '', []
        facets = set()
        usage = bool(re.search(r'\b(?:usage|utilization|utilisation|util|load|'
                               r'percent|percentage)\b', lower))
        free = bool(re.search(r'\b(?:free|available|remaining|left)\b', lower))
        used = bool(re.search(r'\bused\b', lower))
        if gpu_cue:
            gpu_memory = bool(
                re.search(r'\b(?:vram|video memory)\b', lower)
                or re.search(r'\bgpu\s+memory\b', lower))
            if temp_cue:
                facets.add('gpu_temp')
            if (re.search(r'\b(?:utilization|utilisation|util|load)\b',
                          lower)
                    or (usage and not gpu_memory)):
                facets.add('gpu_util')
            if gpu_memory:
                if free:
                    facets.add('vram_free')
                else:
                    # "GPU temperature and VRAM" asks for the used/total
                    # figure even without the words usage/used.
                    facets.add('vram')
        if ram_cue:
            if free:
                facets.add('ram_free')
            elif used:
                facets.add('ram_used')
            elif usage:
                facets.add('ram_percent')
        if cpu_cue:
            if temp_cue:
                facets.add('cpu_temp')
            if usage or re.search(r'\b(?:cpu|processor)\s+(?:usage|load)\b',
                                  lower):
                facets.add('cpu_usage')
        if disk_cue:
            if free:
                facets.add('disk_free')
            elif used:
                facets.add('disk_used')
            elif usage:
                facets.add('disk_percent')
        return metric, sorted(facets)

    @staticmethod
    def _status_metric(lower):
        return LocalTools._status_request(lower)[0]

    @classmethod
    def _recall_query(cls, lower):
        match = cls._RECALL_QUERY.search(lower)
        text = match.group(1) if match else lower
        words = []
        for word in re.findall(r'[^\W_]+', text.casefold(),
                               flags=re.UNICODE):
            if len(word) < 2 or word in cls._RECALL_STOPWORDS:
                continue
            words.append(word)
        return ' '.join(words)[:120]

    def reset(self):
        """Drop conversation-scoped state such as a pending clear."""
        self._pending_clear = None
        self.last = None

    def _clear_intent(self, text, lower):
        """Classify memory deletion: all-clear, scoped forget, or refusal.

        Returns ``(action, target)`` where action is ``'all'``, ``'specific'``,
        ``'reject'``, or ``None``. Negated/GPU/cache/questions never erase.
        """
        pending = self._pending_clear
        if pending is not None:
            if time.monotonic() - pending > self._CLEAR_PENDING_S:
                self._pending_clear = None
            else:
                cleaned = self._clean(text).strip(' .!')
                if self._CONFIRM_YES.match(cleaned):
                    self._pending_clear = None
                    return 'confirmed', ''
                if self._CONFIRM_NO.match(cleaned):
                    self._pending_clear = None
                    return 'cancelled', ''
                self._pending_clear = None
        if not self._CLEAR_VERB.match(lower):
            if (re.match(r'^\s*(?:please\s+)?(?:free|flush|release|clean)\b',
                         lower)
                    and re.search(r'\b(?:memory|vram|cache|gpu)\b', lower)):
                return 'reject', ''
            has_clear_verb = bool(re.search(
                r'\b(?:forget|clear|erase|wipe|delete|remove)\b', lower))
            if has_clear_verb and (
                    re.search(r'\b(?:gpu|vram|graphics|video card|video memory|'
                              r'nvidia)\b', lower)
                    or re.search(r'\bcache\b|\bbuffer\b', lower)):
                return 'reject', ''
            if has_clear_verb and (
                    self._NEGATED.search(lower)
                    or re.search(r'\b(?:did|do|does|why|when|where|who|which|'
                                 r'how)\b', lower)):
                return 'cancelled', ''
            if (re.search(r'\b(?:clear|erase|wipe|delete|remove|forget)\b',
                          lower)
                    and re.search(r'\b(?:memory|memories|remembered|facts?)\b',
                                  lower)):
                return 'cancelled', ''
            return None, ''
        if self._NEGATED.search(lower):
            return 'cancelled', ''
        if re.search(r'\b(?:gpu|vram|graphics|video card|video memory|nvidia)\b',
                     lower):
            # "Clear GPU memory" is a hardware request, never saved facts.
            return 'reject', ''
        if re.search(r'\bcache\b|\bbuffer\b', lower):
            return 'reject', ''
        question = lower.rstrip().endswith('?')
        polite = bool(re.match(r'^\s*(?:(?:please|kindly)\s+)?(?:can|could|'
                               r'would|will)\s+you\b', lower))
        if question and not polite:
            return 'cancelled', ''
        if re.match(r'^\s*(?:what|how|why|when|where|who|which|do|did|does|'
                    r'should|is|are|was|were)\b', lower):
            return 'reject', ''
        if re.search(r'\b(?:except|other than|apart from|but not|excluding)\b',
                     lower):
            # Scoped clearing is not implemented; refusing is safer than
            # silently erasing the fact the user asked to keep.
            return 'scoped_unsupported', ''
        specific = self._FORGET_SPECIFIC.match(text)
        if specific:
            target = self._clean(specific.group(1)).strip(' .?!')
            target = re.sub(
                r'\s+(?:from|out\s+of|in)\s+(?:your\s+|my\s+)?memory\b',
                '', target, flags=re.IGNORECASE).strip()
            if target and not re.fullmatch(
                    r'(?:everything|all|it all|about me|what you know|'
                    r'what you remember|memories|memory|your memory|'
                    r'my memory|saved facts|the facts|that|this|it)',
                    target, re.IGNORECASE):
                if re.match(r'^(?:everything|all|what\s+you\s+(?:know|'
                            r'remember))\b', target, re.IGNORECASE):
                    return 'all', ''
                if re.match(r'^(?:when|if|to|where|what|who|which|why|how)\b',
                            target, re.IGNORECASE):
                    return 'reject', ''
                return 'specific', target
        if self._CLEAR_ALL_TARGET.search(lower):
            return 'all', ''
        return 'reject', ''

    def dispatch(self, text, turn=None):
        """Return (name, JSON-safe result) or (None, None)."""
        lower = self._clean(text).lower()
        if not lower:
            return None, None
        try:
            # Destructive memory intent is classified before keyword tools so
            # "clear GPU memory" or "forget the weather" cannot overfire.
            action, target = self._clear_intent(text, lower)
            if action == 'reject':
                return None, None
            if action == 'scoped_unsupported':
                self.last = ('tool_error', {
                    'error': 'scoped_clear_unsupported',
                    'message': 'I can only clear all saved memories or one '
                               'named fact, sir. Your memory is untouched.'})
                return self.last
            if action == 'cancelled':
                self.last = ('clear_memory', {
                    'saved': True, 'cleared': 0, 'cancelled': True})
                return self.last
            if action == 'confirmed':
                self.last = ('clear_memory', self.toolbox.clear_memory())
                return self.last
            if action == 'all':
                self._pending_clear = time.monotonic()
                self.last = ('clear_memory', {
                    'saved': True, 'cleared': 0,
                    'confirmation_required': True})
                return self.last
            if action == 'specific':
                forget = getattr(self.toolbox, 'forget', None)
                if callable(forget):
                    self.last = ('forget_memory', forget(target[:200]))
                else:
                    self.last = ('forget_memory', {
                        'saved': False,
                        'error': 'Scoped memory deletion is unavailable'})
                return self.last
            # "Can you remember my name?" is a recall question, not a save
            # request. "Remember that ..." stays a save.
            if (self._RECALL_QUESTION.search(lower)
                    and not re.search(r'\bremember\s+(?:that|to)\b', lower)):
                query = self._recall_query(lower)
                self.last = ('recall', self.toolbox.recall(query))
                return self.last
            # Explicit memory intent must win over content keywords. Otherwise
            # "remember that the weather was nice" becomes a live weather
            # lookup and the requested fact is silently lost.
            match = self._REMEMBER.search(text)
            if match:
                fact = re.sub(r'^[\s\-–—.,;:]+', '', match.group(1)).strip()
                fact = re.sub(r'\s+please\s*$', '', fact, flags=re.IGNORECASE)
                fact = fact[:500]
                cleaned = fact.strip(' .?!').casefold()
                if (cleaned in self._REMEMBER_PLACEHOLDERS
                        or self._REMEMBER_REJECT.match(cleaned)
                        or re.search(r'\b(?:is|was|are|were|that|the|a|an)\s*$',
                                     cleaned)
                        or len(re.sub(r'[^\w]+', '', cleaned)) < 2):
                    return None, None
                # "Can you remember that I parked in bay 12?" is a request,
                # not a question about existing memory; strip the mark.
                fact = fact.rstrip(' ?').rstrip() + ('.' if fact.rstrip().endswith('?') else '')
                self.last = ('remember', self.toolbox.remember(fact))
                return self.last
            if self._RECALL_QUESTION.search(lower):
                query = self._recall_query(lower)
                self.last = ('recall', self.toolbox.recall(query))
                return self.last
            if _EVENT_TIME.search(lower):
                # Meetings, trains and flights need a calendar or timetable;
                # never let a 2B model invent a day or departure time.
                self.last = ('calendar_unavailable', {
                    'message': ("I don't have access to your calendar or live "
                                "schedules, sir.")})
                return self.last
            is_time, place, refusal = self._time_request(lower)
            if is_time:
                if refusal:
                    self.last = ('tool_error', {
                        'error': refusal,
                        'message': 'I can only check one place at a time.'})
                    return self.last
                if place:
                    key, multiple = self._resolve_place(place)
                    if multiple:
                        self.last = ('tool_error', {
                            'error': 'multiple_timezones',
                            'message': 'I can only check one place at a time.'})
                        return self.last
                    timezone = _TIMEZONE_PLACES.get(key) if key else None
                    if timezone is None:
                        self.last = ('tool_error', {
                            'error': 'unknown_timezone',
                            'location': place.title(),
                            'message': "I don't know the time zone for %s." % place.title(),
                        })
                        return self.last
                    result = dict(self.toolbox.get_time(timezone))
                    labels = {'uk': 'the UK', 'uae': 'the UAE'}
                    result['location'] = labels.get(key, place.title())
                    result['requested_timezone'] = timezone
                    self.last = ('get_time', result)
                else:
                    self.last = ('get_time', self.toolbox.get_time())
                return self.last
            location = self._weather_location(lower)
            if location:
                result = self.toolbox.get_weather(location, turn or Turn())
                report = (result[0] if isinstance(result, (tuple, list))
                          and result else result)
                if (isinstance(report, dict) and not report.get('error')
                        and re.search(r'\btomorrow\b', lower)):
                    report['requested_day'] = 'tomorrow'
                self.last = ('get_weather', result)
                return self.last
            # Ambient room/home/car temperature has no sensor in this app;
            # do not answer it with GPU telemetry.
            if (re.search(r'\b(?:server room|room|ambient|indoor|hotel|car|'
                          r'classroom)\b', lower)
                    and re.search(r'\b(?:temperature|temp)\b', lower)
                    and not re.search(r'\b(?:gpu|cpu|vram|ram|system status|'
                                      r'hardware)\b', lower)):
                return None, None
            # Advice, risk, or explanation questions are for the model, not a
            # telemetry dump. Direct "what is the GPU temperature" still routes.
            if re.search(r'\b(?:what should (?:we|i) do|what do you recommend|'
                         r'risks?|explain|why)\b', lower):
                return None, None
            metric, facets = self._status_request(lower)
            if metric:
                result = self.toolbox.system_status()
                if isinstance(result, dict):
                    result = dict(result)
                    result['requested_metric'] = metric
                    result['requested_facets'] = facets
                self.last = ('system_status', result)
                return self.last
        except Exception as exc:
            self.last = ('tool_error', {'error': type(exc).__name__, 'message': str(exc)[:300]})
            return self.last
        return None, None
