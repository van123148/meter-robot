"""Disambiguate equipment names, mode words, and physical unit glyphs."""
from . import face_units
from .measurement_units import UNIT_QUANTITY

TOKENS=('?', '#', 'V', 'A', 'kV', 'kA', 'mV', 'mA', 'µV', 'µA', 'nA', 'MV', 'MA', 'Ω', 'kΩ', 'MΩ', 'Hz', 'kHz', 'MHz', '°C', '°F', 'F', 'µF', 'nF', 'pF', 'W', 'kW', 'mW', 'VOLT', 'AMP', 'VOLTMETER', 'AMMETER', 'MILLIVOLTS', 'MILLIAMPERES', 'MICROAMPERES', 'AC', 'DC', 'mVDC', 'mVAC', 'mADC', 'mAAC', 'VDC', 'VAC', 'ADC', 'AAC', 'MAX', 'MIN', 'HOLD', 'AUTO', 'REL', 'RANGE', 'MULTIMETER', 'DIGITAL', 'TRUE RMS', 'INSTRUMENT', 'BATT', 'POWER', 'LO', 'OL', 'TIME', 'rpm', 'km/h')
WEIGHT="mode_word.torchscript"
UNITS={s:s for s in TOKENS[:35] if s in UNIT_QUANTITY}
UNITS.update(VOLT="V",AMP="A",VOLTMETER="V",AMMETER="A",MILLIVOLTS="mV",
      MILLIAMPERES="mA",MICROAMPERES="µA",mVDC="mV",mVAC="mV",mADC="mA",mAAC="mA",
      VDC="V",VAC="V",ADC="A",AAC="A")
def read(image,tags,folder,expired):
    return face_units.words(image,tags,folder,expired,TOKENS,WEIGHT,UNITS)
