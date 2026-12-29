import { assert, describe, test } from 'vitest';

import { GLTFLoader } from '../../../../examples/jsm/loaders/GLTFLoader.js';
import { GLTFGaussianSplatLoaderExtension } from '../../../../examples/jsm/loaders/GLTFGaussianSplatLoaderExtension.js';
import { AnimationMixer } from '../../../../src/animation/AnimationMixer.js';
import { makeClipAdditive } from '../../../../src/animation/AnimationUtils.js';
import { unpackSphericalHarmonicsBand } from '../utils/GaussianSplatTestUtils.js';

const EPS = 1e-6;
const FLOAT = 5126;
const UNSIGNED_BYTE = 5121;

function closeTo( assert, actual, expected, message ) {

	assert.ok( Math.abs( actual - expected ) < EPS, `${ message }: ${ actual } ~= ${ expected }` );

}

function arrayBufferToBase64( buffer ) {

	let binary = '';
	const bytes = new Uint8Array( buffer );

	for ( let i = 0; i < bytes.length; i ++ ) {

		binary += String.fromCharCode( bytes[ i ] );

	}

	return btoa( binary );

}

function createGaussianSplatGLTF( { sphericalHarmonicsDegree = 0 } = {} ) {

	const chunks = [];
	const bufferViews = [];
	const accessors = [];
	const attributes = {};
	let byteOffset = 0;

	function addAccessor( array, type, componentType, normalized = false, min = undefined, max = undefined ) {

		while ( byteOffset % 4 !== 0 ) {

			chunks.push( new Uint8Array( [ 0 ] ) );
			byteOffset ++;

		}

		const bytes = new Uint8Array( array.buffer, array.byteOffset, array.byteLength );
		const bufferView = bufferViews.push( {
			buffer: 0,
			byteOffset,
			byteLength: bytes.byteLength
		} ) - 1;
		const accessor = {
			bufferView,
			componentType,
			count: 1,
			type
		};

		if ( normalized === true ) accessor.normalized = true;
		if ( min !== undefined ) accessor.min = min;
		if ( max !== undefined ) accessor.max = max;

		chunks.push( bytes );
		byteOffset += bytes.byteLength;

		return accessors.push( accessor ) - 1;

	}

	const position = addAccessor( new Float32Array( [ 1, 2, 3 ] ), 'VEC3', FLOAT, false, [ 1, 2, 3 ], [ 1, 2, 3 ] );
	const scale = addAccessor( new Float32Array( [ 2, 3, 4 ] ), 'VEC3', FLOAT );
	const rotation = addAccessor( new Int8Array( [ 0, 0, 0, 127 ] ), 'VEC4', 5120, true );
	const opacity = addAccessor( new Uint8Array( [ 128 ] ), 'SCALAR', UNSIGNED_BYTE, true );
	const sh0 = addAccessor( new Float32Array( [ 0, 0, 0 ] ), 'VEC3', FLOAT );

	attributes.POSITION = position;
	attributes[ 'KHR_gaussian_splatting:SCALE' ] = scale;
	attributes[ 'KHR_gaussian_splatting:ROTATION' ] = rotation;
	attributes[ 'KHR_gaussian_splatting:OPACITY' ] = opacity;
	attributes[ 'KHR_gaussian_splatting:SH_DEGREE_0_COEF_0' ] = sh0;

	for ( let degree = 1; degree <= sphericalHarmonicsDegree; degree ++ ) {

		const coefficientCount = degree * 2 + 1;

		for ( let coefficient = 0; coefficient < coefficientCount; coefficient ++ ) {

			attributes[ `KHR_gaussian_splatting:SH_DEGREE_${ degree }_COEF_${ coefficient }` ] = addAccessor(
				new Float32Array( [ ( coefficient + 1 ) / 128, ( coefficient + 2 ) / 128, ( coefficient + 3 ) / 128 ] ),
				'VEC3',
				FLOAT
			);

		}

	}

	const buffer = new Uint8Array( byteOffset );
	let offset = 0;

	for ( const chunk of chunks ) {

		buffer.set( chunk, offset );
		offset += chunk.byteLength;

	}

	return {
		asset: { version: '2.0' },
		scene: 0,
		scenes: [ { nodes: [ 0 ] } ],
		nodes: [ { mesh: 0 } ],
		meshes: [ {
			primitives: [ {
				mode: 0,
				attributes,
				extensions: {
					KHR_gaussian_splatting: {
						kernel: 'ellipse',
						colorSpace: 'srgb_rec709_display'
					}
				}
			} ]
		} ],
		accessors,
		bufferViews,
		buffers: [ {
			byteLength: buffer.byteLength,
			uri: 'data:application/octet-stream;base64,' + arrayBufferToBase64( buffer.buffer )
		} ],
		extensionsUsed: [ 'KHR_gaussian_splatting' ]
	};

}

describe( 'Addons', () => {

	describe( 'Loaders', () => {

		describe( 'GLTFLoader', () => {

			test( 'child credentials', async () => {

				const loader = new GLTFLoader().setWithCredentials( true );
				const { parser } = await loader.parseAsync( { asset: { version: '2.0' } }, '' );
				assert.strictEqual( parser.fileLoader.withCredentials, true );
				assert.strictEqual( parser.textureLoader.withCredentials, true );

			} );

			test( 'keeps node, mesh and primitive metadata separate without duplicating geometry', async () => {

				const json = {
					asset: { version: '2.0' },
					scenes: [ { nodes: [ 0, 1 ] } ],
					nodes: [ 'A', 'B' ].map( ( id, mesh ) => ( { mesh, name: 'Node' + id, extras: { tag: 'node' + id } } ) ),
					meshes: [ 'A', 'B' ].map( id => ( {
						name: 'Mesh' + id,
						extras: { tag: 'mesh' + id },
						primitives: [ { mode: 0, attributes: { POSITION: 0 }, extras: { tag: 'prim' + id } } ]
					} ) ),
					accessors: [ { componentType: FLOAT, count: 1, type: 'VEC3', min: [ 0, 0, 0 ], max: [ 0, 0, 0 ] } ]
				};

				const loader = new GLTFLoader();
				const { scene, parser } = await loader.setPreserveMeshHierarchy( true ).parseAsync( json, '' );

				for ( const [ index, id ] of [ 'A', 'B' ].entries() ) {

					const node = scene.children[ index ];
					const group = node.children[ 0 ];
					const points = group.children[ 0 ];

					assert.strictEqual( node.name, 'Node' + id );
					assert.strictEqual( node.userData.tag, 'node' + id );
					assert.ok( group.isGroup );
					assert.strictEqual( group.name, 'Mesh' + id );
					assert.strictEqual( group.userData.tag, 'mesh' + id );
					assert.ok( points.isPoints );
					assert.strictEqual( points.userData.tag, 'prim' + id );
					assert.strictEqual( points.geometry.userData.tag, undefined );
					assert.deepEqual( parser.associations.get( node ), { nodes: index } );
					assert.deepEqual( parser.associations.get( group ), { meshes: index } );
					assert.deepEqual( parser.associations.get( points ), { meshes: index, primitives: 0 } );

				}

				const [ a, b ] = scene.children;
				assert.strictEqual( a.children[ 0 ].children[ 0 ].geometry, b.children[ 0 ].children[ 0 ].geometry );

				const legacy = await loader.setPreserveMeshHierarchy( false ).parseAsync( json, '' );
				assert.ok( legacy.scene.children[ 0 ].isPoints );
				assert.strictEqual( legacy.scene.children[ 0 ].geometry.userData.tag, 'primA' );

			} );

			test( 'targets only the animated mesh instance when preserving the hierarchy', async () => {

				const data = new Float32Array( [ 0, 1, 0, 1 ] );
				const json = {
					asset: { version: '2.0' },
					scenes: [ { nodes: [ 0 ] } ],
					nodes: [ { mesh: 0, children: [ 1 ], weights: [ 0.5 ] }, { mesh: 0, name: 'Face_primitive_0_1' } ],
					meshes: [ {
						name: 'Face',
						primitives: [ 0, 1 ].map( id => ( {
							attributes: { POSITION: 0 }, targets: [ { POSITION: 0 } ], extras: { id }
						} ) )
					} ],
					buffers: [ { byteLength: 16, uri: 'data:application/octet-stream;base64,' + arrayBufferToBase64( data.buffer ) } ],
					bufferViews: [ { buffer: 0, byteLength: 16 } ],
					accessors: [
						{ componentType: FLOAT, count: 3, type: 'VEC3', min: [ 0, 0, 0 ], max: [ 0, 0, 0 ] },
						{ bufferView: 0, componentType: FLOAT, count: 2, type: 'SCALAR', min: [ 0 ], max: [ 1 ] },
						{ bufferView: 0, byteOffset: 8, componentType: FLOAT, count: 2, type: 'SCALAR' }
					],
					animations: [ {
						samplers: [ { input: 1, output: 2 } ],
						channels: [ { sampler: 0, target: { node: 0, path: 'weights' } } ]
					} ]
				};

				const { scene, animations } = await new GLTFLoader().setPreserveMeshHierarchy( true ).parseAsync( json, '' );
				const [ group, child ] = scene.children[ 0 ].children;
				const other = child.children[ 0 ];

				assert.deepEqual( group.children.map( mesh => mesh.userData.id ), [ 0, 1 ] );
				assert.strictEqual( group.children[ 0 ].morphTargetInfluences[ 0 ], 0.5 );
				assert.strictEqual( other.children[ 0 ].morphTargetInfluences[ 0 ], 0 );
				const names = [ child, ...group.children, ...other.children ].map( object => object.name );
				assert.strictEqual( new Set( names ).size, 5 );
				assert.deepEqual( animations[ 0 ].tracks.map( track => track.name ),
					group.children.map( mesh => mesh.name + '.morphTargetInfluences' ) );

			} );

			test( 'animates an unnamed mesh node reused across scenes when preserving the hierarchy', async () => {

				const data = new Float32Array( [ 0, 1, 0, 0, 0, 0, 4, 0 ] );
				const json = {
					asset: { version: '2.0' },
					scenes: [ { nodes: [ 0 ] }, { nodes: [ 0 ] } ],
					nodes: [ { mesh: 0 } ],
					meshes: [ { primitives: [ { mode: 0, attributes: { POSITION: 0 } } ] } ],
					buffers: [ { byteLength: 32, uri: 'data:application/octet-stream;base64,' + arrayBufferToBase64( data.buffer ) } ],
					bufferViews: [ { buffer: 0, byteLength: 32 } ],
					accessors: [
						{ componentType: FLOAT, count: 1, type: 'VEC3', min: [ 0, 0, 0 ], max: [ 0, 0, 0 ] },
						{ bufferView: 0, componentType: FLOAT, count: 2, type: 'SCALAR', min: [ 0 ], max: [ 1 ] },
						{ bufferView: 0, byteOffset: 8, componentType: FLOAT, count: 2, type: 'VEC3' }
					],
					animations: [ {
						samplers: [ { input: 1, output: 2 } ],
						channels: [ { sampler: 0, target: { node: 0, path: 'translation' } } ]
					} ]
				};

				const { scenes, animations } = await new GLTFLoader().setPreserveMeshHierarchy( true ).parseAsync( json, '' );

				for ( const scene of scenes ) {

					const mixer = new AnimationMixer( scene );
					mixer.clipAction( animations[ 0 ] ).play();
					mixer.update( 0.5 );
					assert.strictEqual( scene.children[ 0 ].position.y, 2 );

				}

			} );

			test( 'CUBICSPLINE animations can be made additive at an interpolated frame', async () => {

				const buffer = new Float32Array( [
					0, 1,
					0, 0, 0, 1, 2, 3, 0, 0, 0,
					0, 0, 0, 3, 4, 5, 0, 0, 0
				] );
				const json = {
					asset: { version: '2.0' },
					scene: 0,
					scenes: [ { nodes: [ 0 ] } ],
					nodes: [ {} ],
					buffers: [ { byteLength: buffer.byteLength, uri: 'data:application/octet-stream;base64,' + arrayBufferToBase64( buffer.buffer ) } ],
					bufferViews: [ { buffer: 0, byteLength: 8 }, { buffer: 0, byteOffset: 8, byteLength: 72 } ],
					accessors: [
						{ bufferView: 0, componentType: FLOAT, count: 2, type: 'SCALAR', min: [ 0 ], max: [ 1 ] },
						{ bufferView: 1, componentType: FLOAT, count: 6, type: 'VEC3' }
					],
					animations: [ {
						samplers: [ { input: 0, output: 1, interpolation: 'CUBICSPLINE' } ],
						channels: [ { sampler: 0, target: { node: 0, path: 'translation' } } ]
					} ]
				};
				const gltf = await new GLTFLoader().parseAsync( JSON.stringify( json ), '' );
				const clip = gltf.animations[ 0 ];

				makeClipAdditive( clip, 15, clip, 30 );

				assert.deepEqual( Array.from( clip.tracks[ 0 ].values ), [
					0, 0, 0, - 1, - 1, - 1, 0, 0, 0,
					0, 0, 0, 1, 1, 1, 0, 0, 0
				], 'Subtracts the interpolated reference value and preserves tangents' );

			} );

			test( 'preserves mesh and primitive extras with the gaussian splat plugin', async () => {

				const json = createGaussianSplatGLTF();
				json.meshes[ 0 ].extras = { tag: 'mesh' };
				json.meshes[ 0 ].primitives[ 0 ].extras = { tag: 'splat' };

				const loader = new GLTFLoader().setPreserveMeshHierarchy( true );
				loader.register( parser => new GLTFGaussianSplatLoaderExtension( parser ) );
				const { scene } = await loader.parseAsync( json, '' );
				const group = scene.children[ 0 ].children[ 0 ];

				assert.strictEqual( group.userData.tag, 'mesh' );
				assert.ok( group.children[ 0 ].isGaussianSplat );
				assert.strictEqual( group.children[ 0 ].userData.tag, 'splat' );

			} );

			test( 'loads KHR_gaussian_splatting primitives as GaussianSplat', async () => {

				const loader = new GLTFLoader();
				loader.register( function ( parser ) {

					return new GLTFGaussianSplatLoaderExtension( parser );

				} );

				const gltf = await loader.parseAsync( JSON.stringify( createGaussianSplatGLTF() ), '' );
				const mesh = gltf.scene.children[ 0 ];
				const covariances = mesh.splatGeometry.getAttribute( 'covariance' ).array;

				assert.ok( mesh.isGaussianSplat, 'creates GaussianSplat' );
				assert.deepEqual( Array.from( mesh.splatGeometry.getAttribute( 'position' ).array ), [ 1, 2, 3 ], 'loads centers' );
				closeTo( assert, covariances[ 0 ], 4, 'covariance xx' );
				closeTo( assert, covariances[ 3 ], 9, 'covariance yy' );
				closeTo( assert, covariances[ 5 ], 16, 'covariance zz' );
				assert.deepEqual( Array.from( mesh.splatGeometry.getAttribute( 'color' ).array ), [ 128, 128, 128, 128 ], 'loads degree-0 color and opacity' );

			} );

			test( 'loads KHR_gaussian_splatting spherical harmonics attributes', async () => {

				const loader = new GLTFLoader();
				loader.register( function ( parser ) {

					return new GLTFGaussianSplatLoaderExtension( parser );

				} );

				const gltf = await loader.parseAsync( JSON.stringify( createGaussianSplatGLTF( { sphericalHarmonicsDegree: 1 } ) ), '' );
				const mesh = gltf.scene.children[ 0 ];

				assert.deepEqual( Array.from( unpackSphericalHarmonicsBand( mesh.splatGeometry.getAttribute( 'sphericalHarmonics1' ).array, 1, 1 ) ), [
					129, 130, 131,
					130, 131, 132,
					131, 132, 133
				], 'loads SH1 coefficients' );

			} );

		} );

	} );

} );
